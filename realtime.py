"""
realtime_inference.py
=====================
Real-time Fall Detection — Three-Stream GSTCN + MediaPipe Pose (CPU)

Cài đặt:
    pip install opencv-python mediapipe torch numpy

Chạy:
    python realtime_inference.py --model results/seed_42/best_model.pth
    python realtime_inference.py --model best_model.pth --threshold 0.60 --stride 3

Phím tắt khi đang chạy:
    Q / ESC  → thoát
    R        → reset buffer (bắt đầu thu lại sequence)
    +        → tăng threshold +0.05
    -        → giảm threshold -0.05
    S        → bật/tắt skeleton overlay
"""

import argparse
import collections
import time
import warnings
warnings.filterwarnings('ignore')

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS — phải khớp hoàn toàn với train script
# ═══════════════════════════════════════════════════════════════════════════════

NUM_CLASSES     = 2
IN_CHANNELS     = 3
NUM_KEYPOINTS   = 14
SEQ_LEN         = 60
STREAM_CHANNELS = [32, 32, 32, 64, 64, 64, 128, 128, 128]
STREAM_STRIDES  = [ 1,  1,  1,  2,  1,  1,   2,   1,   1]
TCN_KERNEL      = 9
SKIP_BLOCK_IDX  = 2
DROPOUT         = 0.73
DROP_PATH_RATE  = 0.15
CONF_THRESH     = 0.5
INFERENCE_THR   = 0.65
DEVICE          = torch.device('cpu')

# ─── Skeleton topology (từ train script) ─────────────────────────────────────
SKELETON_LINKS = [
    (0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),
    (1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12),
    (7,13),(8,13),
]

PARENT_MAP = {
    13:None, 7:13, 8:13, 1:7, 2:8, 0:1,
    3:1, 4:2, 5:3, 6:4, 9:7, 10:8, 11:9, 12:10,
}

# ─── MediaPipe landmark index → Model keypoint index ─────────────────────────
#
# Model 14 kp:
#   0 = head (nose)       7 = left hip        13 = mid-hip (tính tay)
#   1 = left shoulder     8 = right hip
#   2 = right shoulder    9 = left knee
#   3 = left elbow       10 = right knee
#   4 = right elbow      11 = left ankle
#   5 = left wrist       12 = right ankle
#   6 = right wrist
#
MP_INDEX = {              # model_kp → mediapipe_landmark_index
    0:  0,   # nose
    1:  11,  # left shoulder
    2:  12,  # right shoulder
    3:  13,  # left elbow
    4:  14,  # right elbow
    5:  15,  # left wrist
    6:  16,  # right wrist
    7:  23,  # left hip
    8:  24,  # right hip
    9:  25,  # left knee
    10: 26,  # right knee
    11: 27,  # left ankle
    12: 28,  # right ankle
    #  13 = mid-hip = mean(7, 8)
}


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE — copy nguyên từ train script, KHÔNG sửa
# ═══════════════════════════════════════════════════════════════════════════════

class SkeletonGraph:
    NUM_PARTITIONS = 3
    def __init__(self, num_nodes=NUM_KEYPOINTS):
        self.num_nodes     = num_nodes
        self.neighbor_link = [
            (0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),
            (1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12),
            (7,13),(8,13),
        ]
        self.HIP_DIST = {13:0,7:1,8:1,1:2,2:2,9:2,10:2,
                         0:3,3:3,4:3,11:3,12:3,5:4,6:4}
        self.A = self._build_adjacency()

    def _build_adjacency(self):
        K, V = self.NUM_PARTITIONS, self.num_nodes
        A    = np.zeros((K, V, V), dtype=np.float32)
        for i in range(V): A[0, i, i] = 1.0
        for i, j in self.neighbor_link:
            di, dj = self.HIP_DIST[i], self.HIP_DIST[j]
            if   di < dj: A[1,j,i]=1; A[2,i,j]=1
            elif dj < di: A[1,i,j]=1; A[2,j,i]=1
            else:         A[1,i,j]=A[1,j,i]=1
        for k in range(K): A[k] = self._sym_norm(A[k])
        return A

    @staticmethod
    def _sym_norm(A):
        A    = A + np.eye(A.shape[0])
        d    = A.sum(axis=1)
        dinv = np.where(d > 0, d**-0.5, 0.0)
        D    = np.diag(dinv)
        return D @ A @ D


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep  = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep) / keep
        return x * mask


class AdaptiveSGC(nn.Module):
    def __init__(self, in_ch, out_ch, num_nodes, num_partitions):
        super().__init__()
        self.K       = num_partitions
        self.conv    = nn.Conv2d(in_ch, out_ch * num_partitions, kernel_size=1)
        self.A_adapt = nn.Parameter(torch.zeros(num_partitions, num_nodes, num_nodes))

    def forward(self, x, A_static):
        A_eff    = A_static + torch.tanh(self.A_adapt)
        N,_,T,V  = x.shape
        x        = self.conv(x).view(N, self.K, -1, T, V)
        return torch.einsum('kvw,nkctv->nctw', A_eff, x)


class SepTCN(nn.Module):
    def __init__(self, channels, kernel_size=9, stride=1):
        super().__init__()
        pad          = (kernel_size - 1) // 2
        self.dw      = nn.Conv2d(channels, channels, (kernel_size,1),(stride,1),(pad,0),groups=channels)
        self.bn1     = nn.BatchNorm2d(channels)
        self.pw      = nn.Conv2d(channels, channels, 1)
        self.bn2     = nn.BatchNorm2d(channels)
        self.relu    = nn.ReLU(inplace=True)
        self.tmp_maxpool = nn.MaxPool2d((kernel_size,1),(stride,1),(pad,0))

    def forward(self, x):
        res = self.tmp_maxpool(x)
        x   = self.relu(self.bn1(self.dw(x)))
        x   = self.relu(self.bn2(self.pw(x)))
        return x + res


class GSTCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_nodes, num_partitions, stride=1, drop_path_rate=0.0):
        super().__init__()
        self.sgc       = AdaptiveSGC(in_ch, out_ch, num_nodes, num_partitions)
        self.sgc_bn    = nn.BatchNorm2d(out_ch)
        self.res_conv  = (nn.Sequential(nn.Conv2d(in_ch, out_ch, 1), nn.BatchNorm2d(out_ch))
                          if in_ch != out_ch else nn.Identity())
        self.sp_pool   = nn.MaxPool2d((1,3),(1,1),(0,1))
        self.sep_tcn   = SepTCN(out_ch, TCN_KERNEL, stride)
        self.drop_path = DropPath(drop_path_rate)
        self.relu      = nn.ReLU(inplace=True)

    def forward(self, x, A):
        x_sgc = self.sgc_bn(self.sgc(x, A))
        x_res = self.relu(self.drop_path(x_sgc) + self.res_conv(x))
        x_sp  = self.sp_pool(x_res)
        return self.relu(self.drop_path(self.sep_tcn(x_sp)))


class StreamEncoder(nn.Module):
    def __init__(self, in_channels, adjacency, channels, strides):
        super().__init__()
        K, V, _    = adjacency.shape
        self.register_buffer('A', torch.tensor(adjacency, dtype=torch.float32))
        self.input_bn   = nn.BatchNorm2d(in_channels)
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 1),
            nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True))
        n_blocks, blocks, prev = len(channels), [], channels[0]
        for i, (ch, st) in enumerate(zip(channels, strides)):
            dpr = DROP_PATH_RATE * i / max(1, n_blocks - 1)
            blocks.append(GSTCNBlock(prev, ch, V, K, st, drop_path_rate=dpr))
            prev = ch
        self.blocks      = nn.ModuleList(blocks)
        self.spatial_gap = nn.AdaptiveAvgPool2d((None, 1))

    def forward(self, x):
        x     = self.input_proj(self.input_bn(x))
        early = None
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.A)
            if i == SKIP_BLOCK_IDX:
                early = x
        return self.spatial_gap(x).squeeze(-1), early


class CrossStreamSkip(nn.Module):
    def __init__(self, early_ch, final_ch):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(early_ch, final_ch, 1),
            nn.BatchNorm2d(final_ch), nn.ReLU(inplace=True))
        self.spatial_gap = nn.AdaptiveAvgPool2d((None, 1))

    def forward(self, ej, em, ea):
        return self.spatial_gap(self.proj(ej + em + ea)).squeeze(-1)


class ConfidenceMasking(nn.Module):
    def __init__(self, conf_threshold=CONF_THRESH):
        super().__init__()
        self.threshold = conf_threshold

    def forward(self, feats, x_joint):
        T_prime = feats[0].shape[-1]
        conf    = x_joint[:, 2, :, :].mean(dim=-1)
        conf_ds = F.adaptive_avg_pool1d(conf.unsqueeze(1).float(), T_prime).squeeze(1)
        mask    = (conf_ds > self.threshold).float().unsqueeze(1)
        return [f * mask for f in feats], mask


class ClassificationModule(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, num_classes=2, dropout=0.5):
        super().__init__()
        self.fc1    = nn.Conv1d(in_dim, hidden_dim, 1)
        self.lrelu1 = nn.LeakyReLU(0.1, inplace=True)
        self.ln     = nn.LayerNorm(hidden_dim)
        self.lrelu2 = nn.LeakyReLU(0.1, inplace=True)
        self.drop   = nn.Dropout(p=dropout)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, mask):
        x     = self.lrelu1(self.fc1(x))
        x     = self.lrelu2(self.ln(x.permute(0,2,1)).permute(0,2,1))
        x     = self.drop(x)
        x_avg = (x * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        return self.fc_out(x_avg)


class ThreeStreamGSTCN(nn.Module):
    def __init__(self, in_channels=IN_CHANNELS, num_classes=NUM_CLASSES,
                 skeleton_adj=None, channels=STREAM_CHANNELS,
                 strides=STREAM_STRIDES, dropout=DROPOUT):
        super().__init__()
        if skeleton_adj is None:
            skeleton_adj = SkeletonGraph().A
        self.stream_joint  = StreamEncoder(in_channels, skeleton_adj, channels, strides)
        self.stream_motion = StreamEncoder(in_channels, skeleton_adj, channels, strides)
        self.stream_angle  = StreamEncoder(in_channels, skeleton_adj, channels, strides)
        early_ch           = channels[SKIP_BLOCK_IDX]
        final_ch           = channels[-1]
        self.cross_skip    = CrossStreamSkip(early_ch, final_ch)
        self.masking       = ConfidenceMasking(CONF_THRESH)
        self.classifier    = ClassificationModule(4 * final_ch, 128, num_classes, dropout)

    def forward(self, x_joint, x_motion, x_angle):
        f1, ej  = self.stream_joint(x_joint)
        f2, em  = self.stream_motion(x_motion)
        f3, ea  = self.stream_angle(x_angle)
        T_prime = f1.shape[-1]
        f_skip  = F.adaptive_avg_pool1d(self.cross_skip(ej, em, ea), T_prime)
        masked, mask = self.masking([f1, f2, f3, f_skip], x_joint)
        feat    = torch.cat(masked, dim=1)
        return self.classifier(feat, mask)


# ═══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING — giống hệt train script
# ═══════════════════════════════════════════════════════════════════════════════

def compute_motion_np(j: np.ndarray) -> np.ndarray:
    """j: (T, V, 3) → motion stream (T, V, 3)"""
    m           = np.zeros_like(j)
    m[1:]       = j[1:] - j[:-1]
    m[:, :, 2]  = j[:, :, 2]      # giữ nguyên confidence channel
    return m


def compute_angle_np(j: np.ndarray) -> np.ndarray:
    """j: (T, V, 3) → angle stream (T, V, 3)"""
    F, V, _ = j.shape
    angle   = np.zeros((F, V, 3), dtype=np.float32)
    for v in range(V):
        p = PARENT_MAP[v]
        if p is None:
            angle[:, v, 0] = 1.0
            angle[:, v, 2] = j[:, v, 2]
        else:
            dy = j[:, v, 1] - j[:, p, 1]
            dx = j[:, v, 0] - j[:, p, 0]
            th = np.arctan2(dy, dx)
            angle[:, v, 0] = np.cos(th)
            angle[:, v, 1] = np.sin(th)
            angle[:, v, 2] = np.minimum(j[:, v, 2], j[:, p, 2])
    return angle


def extract_keypoints(landmarks, frame_w: int, frame_h: int) -> np.ndarray:
    """
    Chuyển MediaPipe landmarks → numpy (14, 3) [x_px, y_px, visibility]
    KP 13 (mid-hip) = trung bình của left_hip(7) và right_hip(8).
    """
    kps = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    for model_idx, mp_idx in MP_INDEX.items():
        lm              = landmarks[mp_idx]
        kps[model_idx, 0] = lm.x * frame_w
        kps[model_idx, 1] = lm.y * frame_h
        kps[model_idx, 2] = lm.visibility
    # mid-hip
    kps[13, 0] = (kps[7, 0] + kps[8, 0]) / 2.0
    kps[13, 1] = (kps[7, 1] + kps[8, 1]) / 2.0
    kps[13, 2] = min(kps[7, 2], kps[8, 2])
    return kps


def prepare_model_input(buffer: np.ndarray):
    """
    buffer: (SEQ_LEN, 14, 3)
    Returns 3 tensors, mỗi cái shape (1, 3, SEQ_LEN, 14)
    """
    j = buffer.copy()
    m = compute_motion_np(j)
    a = compute_angle_np(j)

    def to_tensor(arr: np.ndarray) -> torch.Tensor:
        # (T, V, C) → (C, T, V) → (1, C, T, V)
        return torch.FloatTensor(arr.transpose(2, 0, 1)).unsqueeze(0)

    return to_tensor(j), to_tensor(m), to_tensor(a)


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

# BGR colors
_FALL_COL   = (45,  45,  220)   # đỏ
_SAFE_COL   = (50,  200,  80)   # xanh lá
_WARN_COL   = (0,   190, 220)   # vàng cam
_SKEL_COL   = (200, 200, 200)   # xám khớp xương
_KP_COL     = (0,   230, 230)   # vàng keypoint

def draw_skeleton(frame: np.ndarray, kps: np.ndarray, conf_thresh: float = 0.3):
    for i, j in SKELETON_LINKS:
        if kps[i, 2] > conf_thresh and kps[j, 2] > conf_thresh:
            pt1 = (int(kps[i, 0]), int(kps[i, 1]))
            pt2 = (int(kps[j, 0]), int(kps[j, 1]))
            cv2.line(frame, pt1, pt2, _SKEL_COL, 2, cv2.LINE_AA)
    for v in range(NUM_KEYPOINTS):
        if kps[v, 2] > conf_thresh:
            pt = (int(kps[v, 0]), int(kps[v, 1]))
            cv2.circle(frame, pt, 4, _KP_COL, -1, cv2.LINE_AA)


def draw_prob_bar(frame: np.ndarray, prob: float, thr: float, is_fall: bool):
    """Thanh xác suất fall ở góc phải màn hình."""
    h, w   = frame.shape[:2]
    bx, by = w - 52, 50
    bh, bw = h - 100, 26
    color  = _FALL_COL if is_fall else _SAFE_COL

    # nền
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (40, 40, 40), -1)
    # fill
    fill = int(bh * np.clip(prob, 0.0, 1.0))
    if fill > 0:
        cv2.rectangle(frame, (bx, by + bh - fill), (bx + bw, by + bh), color, -1)
    # đường ngưỡng
    thr_y = by + bh - int(bh * thr)
    cv2.line(frame, (bx - 5, thr_y), (bx + bw + 5, thr_y), (255, 255, 255), 2)
    # chữ
    cv2.putText(frame, f"{prob:.2f}", (bx - 4, by + bh + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
    cv2.putText(frame, "FALL%", (bx - 4, by - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 190, 190), 1)


def draw_hud(frame: np.ndarray, state: dict):
    h, w    = frame.shape[:2]
    is_fall = state['is_fall']
    prob    = state['prob']
    fps     = state['fps']
    buf_pct = state['buf_pct']
    thr     = state['thr']
    n_inf   = state['n_inference']

    # ── banner trên ──────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 48), (20, 20, 20), -1)
    label = "  FALL DETECTED  " if is_fall else "  NORMAL  "
    col   = _FALL_COL if is_fall else _SAFE_COL
    cv2.putText(frame, label, (10, 36),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, col, 2, cv2.LINE_AA)

    # ── buffering warning ────────────────────────────────────────────────────
    if buf_pct < 100:
        msg = f"Buffering {buf_pct:.0f}% ({int(buf_pct * SEQ_LEN / 100)}/{SEQ_LEN} frames)"
        cv2.putText(frame, msg, (10, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, _WARN_COL, 2)

    # ── info bar dưới ────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, h - 30), (w, h), (20, 20, 20), -1)
    info = f"FPS:{fps:.1f}  THR:{thr:.2f}  INF:{n_inf}  [R]reset [+/-]thr [S]skel [Q]quit"
    cv2.putText(frame, info, (8, h - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1)

    # ── prob bar bên phải ────────────────────────────────────────────────────
    draw_prob_bar(frame, prob, thr, is_fall)

    # ── viền đỏ nhấp nháy khi fall ──────────────────────────────────────────
    if is_fall and (int(time.time() * 2.5) % 2 == 0):
        cv2.rectangle(frame, (2, 2), (w - 2, h - 2), _FALL_COL, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(model_path: str) -> ThreeStreamGSTCN:
    model = ThreeStreamGSTCN().to(DEVICE)
    ckpt  = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()
    # Tắt dropout khi inference
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    print(f"✅  Model loaded: {model_path}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total_params:,}")
    return model


def run(model_path: str,
        camera_id: int = 0,
        threshold: float = INFERENCE_THR,
        stride: int = 5,
        show_skeleton: bool = True):
    """
    Parameters
    ----------
    model_path    : đường dẫn tới best_model.pth
    camera_id     : index webcam (0 = mặc định)
    threshold     : ngưỡng xác suất fall (khuyên dùng Youden từ metrics.json)
    stride        : chạy inference mỗi N frame — giảm CPU load
                    (stride=3 phản ứng nhanh hơn, stride=8 nhẹ hơn)
    show_skeleton : vẽ skeleton overlay
    """
    model = load_model(model_path)

    # ── MediaPipe ─────────────────────────────────────────────────────────────
    mp_pose = mp.solutions.pose
    pose    = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,          # 0=lite(nhanh hơn), 1=full, 2=heavy
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ── Camera ───────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"❌  Không mở được camera {camera_id}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"   Camera: {frame_w}×{frame_h}")

    # ── State ─────────────────────────────────────────────────────────────────
    kp_buffer   = collections.deque(maxlen=SEQ_LEN)
    fall_prob   = 0.0
    is_fall     = False
    n_inference = 0
    frame_count = 0
    fps_deque   = collections.deque(maxlen=30)
    t_prev      = time.time()

    print(f"\n▶  Đang chạy | Threshold={threshold:.2f} | Stride={stride}")
    print("   Phím: Q=thoát  R=reset buffer  +/-=thr  S=skeleton\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠  Đọc camera thất bại, thử lại …")
            time.sleep(0.05)
            continue

        frame_count += 1

        # ── Pose estimation ───────────────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        detected = result.pose_landmarks is not None
        if detected:
            kps = extract_keypoints(result.pose_landmarks.landmark, frame_w, frame_h)
            kp_buffer.append(kps)
            if show_skeleton:
                draw_skeleton(frame, kps)
        else:
            # Không detect → frame zero-confidence (model tự handle qua masking)
            kp_buffer.append(np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32))

        # ── Inference ─────────────────────────────────────────────────────────
        if len(kp_buffer) == SEQ_LEN and frame_count % stride == 0:
            buf_arr = np.stack(list(kp_buffer), axis=0)   # (60, 14, 3)
            with torch.no_grad():
                xj, xm, xa = prepare_model_input(buf_arr)
                logits      = model(xj, xm, xa)
                probs       = torch.softmax(logits, dim=1)
                fall_prob   = float(probs[0, 1].item())
                is_fall     = fall_prob >= threshold
                n_inference += 1

        # ── FPS ───────────────────────────────────────────────────────────────
        t_now = time.time()
        fps_deque.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        fps    = float(np.mean(fps_deque))

        # ── HUD ───────────────────────────────────────────────────────────────
        draw_hud(frame, dict(
            is_fall     = is_fall,
            prob        = fall_prob,
            fps         = fps,
            buf_pct     = 100.0 * len(kp_buffer) / SEQ_LEN,
            thr         = threshold,
            n_inference = n_inference,
        ))

        cv2.imshow("Fall Detection — Three-Stream GSTCN", frame)

        # ── Phím tắt ──────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):               # Q / ESC → thoát
            break
        elif key == ord('r'):                   # R → reset
            kp_buffer.clear()
            fall_prob, is_fall = 0.0, False
            print(f"🔄  Buffer reset (frame {frame_count})")
        elif key == ord('+') or key == ord('='):
            threshold = min(0.99, threshold + 0.05)
            print(f"   Threshold ↑ = {threshold:.2f}")
        elif key == ord('-'):
            threshold = max(0.01, threshold - 0.05)
            print(f"   Threshold ↓ = {threshold:.2f}")
        elif key == ord('s'):
            show_skeleton = not show_skeleton
            print(f"   Skeleton overlay: {'ON' if show_skeleton else 'OFF'}")

    cap.release()
    pose.close()
    cv2.destroyAllWindows()
    print(f"\n✅  Kết thúc  |  Tổng frame={frame_count}  Inference runs={n_inference}")


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time fall detection — Three-Stream GSTCN + MediaPipe (CPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str,
        default="results/seed_42/best_model.pth",
        help="Đường dẫn tới file best_model.pth",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Index camera (0 = webcam mặc định)",
    )
    parser.add_argument(
        "--threshold", type=float, default=INFERENCE_THR,
        help="Ngưỡng xác suất fall (khuyên dùng optimal_thr từ metrics.json)",
    )
    parser.add_argument(
        "--stride", type=int, default=5,
        help="Chạy inference mỗi N frame (3=nhanh hơn, 8=nhẹ CPU hơn)",
    )
    parser.add_argument(
        "--no-skeleton", action="store_true",
        help="Tắt vẽ skeleton",
    )
    parser.add_argument(
        "--complexity", type=int, default=1, choices=[0, 1, 2],
        help="MediaPipe model_complexity (0=lite/nhanh, 1=full, 2=heavy)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Three-Stream GSTCN — Real-time Fall Detection (CPU)")
    print("=" * 60)

    run(
        model_path    = args.model,
        camera_id     = args.camera,
        threshold     = args.threshold,
        stride        = args.stride,
        show_skeleton = not args.no_skeleton,
    )