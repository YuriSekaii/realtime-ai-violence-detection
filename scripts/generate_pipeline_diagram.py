import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
import os


def create_pipeline_diagram(output_path='assets/inference_pipeline.png', dpi=200):
    output_path = os.path.normpath(os.path.abspath(output_path))
    fig = plt.figure(figsize=(20.0, 13.2), dpi=dpi, facecolor='#ffffff')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150.0)
    ax.set_ylim(0, 106.0)
    ax.axis('off')

    # Palette definition (matches original clean 3-stage palette)
    C_OUTSIDE_BG = '#f8fafc'
    C_STAGE1_BG = '#f0fdf4'
    C_STAGE1_BORDER = '#16a34a'
    C_STAGE2A_BG = '#eff6ff'
    C_STAGE2A_BORDER = '#2563eb'
    C_STAGE2B_BG = '#faf5ff'
    C_STAGE2B_BORDER = '#9333ea'

    C_BOX_BG = '#ffffff'
    C_BOX_BORDER = '#334155'
    C_DIAMOND_BG = '#ffffff'
    C_DIAMOND_BORDER = '#1e293b'
    C_TEXT = '#0f172a'
    C_NOTE_TEXT = '#475569'
    C_ARROW = '#1e293b'

    C_VIOLENCE_BG = '#fee2e2'
    C_VIOLENCE_BORDER = '#b91c1c'
    C_VIOLENCE_TEXT = '#991b1b'

    C_DISMISS_BG = '#f1f5f9'
    C_DISMISS_BORDER = '#64748b'
    C_DISMISS_TEXT = '#334155'

    C_CHAMP_BG = '#fef3c7'
    C_CHAMP_BORDER = '#d97706'
    C_CHAMP_TEXT = '#92400e'

    ax.add_patch(Rectangle((0, 0), 150.0, 106.0, facecolor=C_OUTSIDE_BG, edgecolor='none', zorder=0))

    def draw_box(x, y, w, h, title_text, box_type='standard', font_sz=9.8, subtext=None, title_color=None, sub_font_sz=8.0):
        if box_type == 'violence':
            fc, ec, tc, lw = C_VIOLENCE_BG, C_VIOLENCE_BORDER, C_VIOLENCE_TEXT, 2.4
        elif box_type == 'dismiss':
            fc, ec, tc, lw = C_DISMISS_BG, C_DISMISS_BORDER, C_DISMISS_TEXT, 1.6
        elif box_type == 'champ':
            fc, ec, tc, lw = C_CHAMP_BG, C_CHAMP_BORDER, C_CHAMP_TEXT, 2.0
        else:
            fc, ec, tc, lw = C_BOX_BG, C_BOX_BORDER, C_TEXT, 1.8

        if title_color:
            tc = title_color

        rect = Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(rect)

        if subtext:
            ax.text(x, y + 1.15, title_text, ha='center', va='center',
                    fontsize=font_sz, fontweight='bold', family='sans-serif',
                    color=tc, linespacing=1.18, zorder=3)
            ax.text(x, y - h / 2 + 1.35, subtext, ha='center', va='center',
                    fontsize=sub_font_sz, family='sans-serif', color=C_NOTE_TEXT, zorder=3)
        else:
            ax.text(x, y, title_text, ha='center', va='center',
                    fontsize=font_sz, fontweight='bold', family='sans-serif',
                    color=tc, linespacing=1.22, zorder=3)
        return (x, y, w, h)

    def draw_diamond(x, y, w, h, text, font_sz=8.8):
        vertices = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        poly = Polygon(vertices, closed=True, facecolor=C_DIAMOND_BG,
                       edgecolor=C_DIAMOND_BORDER, linewidth=1.8, zorder=2)
        ax.add_patch(poly)
        ax.text(x, y, text, ha='center', va='center',
                fontsize=font_sz, fontweight='bold', family='sans-serif',
                color=C_TEXT, linespacing=1.18, zorder=3)

    def draw_arrow(x1, y1, x2, y2, zorder=4, color=C_ARROW, lw=1.8):
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                                arrowstyle='-|>', mutation_scale=14,
                                linewidth=lw, color=color, zorder=zorder)
        ax.add_patch(arrow)

    def draw_polyline_arrow(points, zorder=4, color=C_ARROW, lw=1.8):
        for i in range(len(points) - 2):
            ax.add_line(Line2D([points[i][0], points[i + 1][0]], [points[i][1], points[i + 1][1]],
                               color=color, linewidth=lw, zorder=zorder))
        draw_arrow(points[-2][0], points[-2][1], points[-1][0], points[-1][1], zorder=zorder, color=color, lw=lw)

    # Master Title
    ax.text(75.0, 102.5,
            "Real-Time AI Violence Detection System: End-to-End 3-Stage TensorRT FP16 Architecture",
            ha='center', va='center', fontsize=15.0, fontweight='heavy', family='sans-serif', color='#0f172a')

    # =========================================================================
    # STAGE 1: ALWAYS-ON WEAPON SCREENING + MOTION GATE
    # =========================================================================
    ax.add_patch(Rectangle((2.5, 71.0), 145.0, 28.0,
                           facecolor=C_STAGE1_BG, edgecolor=C_STAGE1_BORDER,
                           linestyle='--', linewidth=1.8, zorder=1))
    ax.text(75.0, 96.8,
            "STAGE 1: Always-On Weapon Screening & Per-Track Motion Gating (384x640 TensorRT FP16)",
            ha='center', va='center', fontsize=12.2, fontweight='bold', family='sans-serif', color='#14532d', zorder=3)
    ax.text(4.5, 72.8,
            "Subsamples 1 in 10 frames (3 FPS idle) • Blocks 100% (22/22) non-weapon confuser hits before Stage 2a",
            ha='left', va='center', fontsize=9.0, family='sans-serif', color='#166534', zorder=3)

    y_s1, h_s1 = 84.5, 8.6

    # 1. Stream
    draw_box(12.5, y_s1, 16.0, h_s1, "Live Video\nStream (30 FPS)", subtext="RTSP / USB Camera")
    draw_arrow(20.5, y_s1, 25.0, y_s1)

    # 2. TurboJPEG Ring Buffer
    draw_box(34.5, y_s1, 19.0, h_s1, "TurboJPEG SIMD\nRing Buffer", subtext="1,200 frames (~188.5 MB, -97.5%)", sub_font_sz=7.2)
    draw_arrow(44.0, y_s1, 48.0, y_s1)

    # 3. 3 FPS Subsample
    draw_box(55.5, y_s1, 15.0, h_s1, "3 FPS Scan\n(1 in 10 Frames)", subtext="Idle power saver")
    draw_arrow(63.0, y_s1, 67.5, y_s1)

    # 4. YOLO26n kd26x FP16
    draw_box(78.0, y_s1, 21.0, h_s1, "YOLO26n kd26x FP16\n(1.32 ms 3050 / 2.21 ms Orin)", subtext="conf=0.22, NMS IoU=0.50", font_sz=9.2)
    draw_arrow(88.5, y_s1, 93.0, y_s1)

    # 5. Per-Track 3-Hit WeaponMotionGate
    w_d1, h_d1 = 21.0, 12.2
    x_d1 = 103.5
    draw_diamond(x_d1, y_s1, w_d1, h_d1, "Per-Track 3-Hit\nMotion Gate?\n(move>=0.15, hits=3)", font_sz=8.2)

    # Loopback NO / Static
    draw_polyline_arrow([(x_d1, y_s1 + h_d1 / 2), (x_d1, 94.0), (55.5, 94.0), (55.5, y_s1 + h_s1 / 2)])
    ax.text(x_d1 + 1.0, 92.4, "NO / Static", ha='left', va='center', fontsize=8.8, fontweight='bold', color='#14532d', zorder=4)

    # Arrow YES -> Arm Stage 2a
    draw_arrow(x_d1 + w_d1 / 2, y_s1, 121.0, y_s1)
    ax.text(117.5, y_s1 + 1.1, "YES", ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#0f172a', zorder=4)

    # 6. Arm / Extend Stage 2a
    draw_box(133.0, y_s1, 24.0, h_s1, "Arm / Extend Stage 2a\n(+3.0 s Active Window)", subtext="Triggers 30 FPS pose audit", box_type='champ')

    # Stage 1 -> Stage 2a connector
    draw_polyline_arrow([(133.0, y_s1 - h_s1 / 2), (133.0, 69.8), (15.5, 69.8), (15.5, 58.2 + 8.6 / 2)], color='#2563eb', lw=2.0)

    # =========================================================================
    # STAGE 2A: POSE TRACKING, NORMALIZATION & HAND GATE
    # =========================================================================
    ax.add_patch(Rectangle((2.5, 44.5), 145.0, 24.0,
                           facecolor=C_STAGE2A_BG, edgecolor=C_STAGE2A_BORDER,
                           linestyle='--', linewidth=1.8, zorder=1))
    ax.text(75.0, 66.2,
            "STAGE 2a: Threat-Actor Pose Tracking, Normalization & Hand Proximity Gate (30 FPS Armed)",
            ha='center', va='center', fontsize=12.2, fontweight='bold', family='sans-serif', color='#1e3a8a', zorder=3)
    ax.text(4.5, 46.2,
            "80% keypoint cache reuse • ByteTrack ID lock (0 swaps) • Cold-start strided catch-up (0 dropped frames)",
            ha='left', va='center', fontsize=9.0, family='sans-serif', color='#1d4ed8', zorder=3)

    y_s2a, h_s2a = 58.2, 8.6

    # 1. Sliding Window
    draw_box(15.5, y_s2a, 21.0, h_s2a, "50-Frame Sliding Window\n(10-Frame Stride)", subtext="40/50 frames cached")
    draw_arrow(26.0, y_s2a, 30.5, y_s2a)

    # 2. YOLO26n-Pose kd26x FP16 + ByteTrack
    draw_box(42.5, y_s2a, 24.0, h_s2a, "YOLO26n-Pose kd26x FP16\n+ ByteTrack Lock", subtext="1.41 ms 3050 / 2.40 ms Orin", font_sz=9.3)
    draw_arrow(54.5, y_s2a, 59.0, y_s2a)

    # 3. Torso-Scale Normalization
    draw_box(70.5, y_s2a, 23.0, h_s2a, "Torso-Scale Norm\n(L_torso) & Smoothing", subtext="17 keypoints, float32 safe", font_sz=9.3)
    draw_arrow(82.0, y_s2a, 87.0, y_s2a)

    # 4. Hand Gate Diamond
    w_d2a, h_d2a = 20.0, 11.4
    x_d2a = 97.0
    draw_diamond(x_d2a, y_s2a, w_d2a, h_d2a, "Hand Gate:\nwrist <= 0.5 torso?", font_sz=8.6)

    # Drop Far / No Person
    draw_arrow(x_d2a, y_s2a - h_d2a / 2, x_d2a, 49.6 + 2.2)
    ax.text(x_d2a + 1.0, 51.4, "NO (Far)", ha='left', va='center', fontsize=8.2, fontweight='bold', color='#475569', zorder=4)
    draw_box(x_d2a, 48.0, 18.0, 3.6, "CLIP DROPPED", box_type='dismiss', font_sz=8.2)

    # YES -> Dual Formatter
    draw_arrow(x_d2a + w_d2a / 2, y_s2a, 115.5, y_s2a)
    ax.text(111.2, y_s2a + 1.1, "YES", ha='center', va='bottom', fontsize=9.0, fontweight='bold', color='#0f172a', zorder=4)

    # 5. Dual Formatter
    draw_box(130.5, y_s2a, 30.0, h_s2a, "Dual-Representation Formatter\n(2D Graph + 3D Heatmaps)", subtext="Coords (1,2,50,17,1) & Heatmap (1,17,50,56,56)", box_type='champ', font_sz=9.2, sub_font_sz=7.2)


    # =========================================================================
    # STAGE 2B: RELABEL_V1 3-MODEL OUTPUT BLEND (TENSORRT FP16)
    # =========================================================================
    ax.add_patch(Rectangle((2.5, 2.0), 145.0, 39.2,
                           facecolor=C_STAGE2B_BG, edgecolor=C_STAGE2B_BORDER,
                           linestyle='--', linewidth=1.8, zorder=1))
    ax.text(75.0, 39.2,
            "STAGE 2b: Frame-Exact Action Ensemble (relabel_v1 3-Model Output Blend, TensorRT FP16)",
            ha='center', va='center', fontsize=12.2, fontweight='bold', family='sans-serif', color='#581c87', zorder=3)
    ax.text(4.5, 3.7,
            "Trained on 358 frame-exact relabeled items • 0.945–0.978 Window AUC • PyTorch–TensorRT parity <= 0.000691 • 3.83 ms/clip (RTX 3090)",
            ha='left', va='center', fontsize=9.0, family='sans-serif', color='#6b21a8', zorder=3)

    # Three parallel models on the left (x = 24.0)
    x_m = 24.0
    w_m, h_m = 33.0, 7.2
    y_m1, y_m2, y_m3 = 31.8, 22.0, 12.2

    # Stage 2a -> Stage 2b connector (clean left bus feeding all 3 parallel models)
    ax.add_line(Line2D([130.5, 130.5], [y_s2a - h_s2a / 2, 42.2], color='#9333ea', linewidth=2.0, zorder=3))
    ax.add_line(Line2D([130.5, 5.5], [42.2, 42.2], color='#9333ea', linewidth=2.0, zorder=3))
    ax.add_line(Line2D([5.5, 5.5], [y_m3, 42.2], color='#9333ea', linewidth=2.0, zorder=3))

    draw_box(x_m, y_m1, w_m, h_m, "PoseConv3D Tier 3 (relabel_v1)\n(598k params, 3D Heatmap CNN)", subtext="0.70 ms Graph (AGX Orin)", font_sz=9.2)
    draw_box(x_m, y_m2, w_m, h_m, "PoseConv3D DT3 (relabel_v1)\n(598k params, RKD-Distilled)", subtext="0.69 ms Graph (Zero-Copy Heatmap)", box_type='champ', font_sz=9.2)
    draw_box(x_m, y_m3, w_m, h_m, "9-Block ST-GCN (relabel_v1)\n(3.01M params, 2D Pose Graph)", subtext="0.84 ms Graph (Static M=1)", font_sz=9.2)

    draw_arrow(5.5, y_m1, x_m - w_m / 2, y_m1, color='#9333ea', lw=1.8)
    draw_arrow(5.5, y_m2, x_m - w_m / 2, y_m2, color='#9333ea', lw=1.8)
    draw_arrow(5.5, y_m3, x_m - w_m / 2, y_m3, color='#9333ea', lw=1.8)

    # Blend box (x = 63.0, y = 22.0)
    x_blend, w_blend, h_blend = 64.0, 26.0, 10.0
    draw_box(x_blend, y_m2, w_blend, h_blend,
             "Standardized Output Blend\n(Mean Z-Score Logits)",
             subtext="Calibrated at normal_q99 = 2.3663", font_sz=9.6)

    # Connect 3 models -> Blend
    x_join = 46.0
    ax.add_line(Line2D([x_m + w_m / 2, x_join], [y_m1, y_m1], color='#7e22ce', linewidth=1.8, zorder=3))
    ax.add_line(Line2D([x_m + w_m / 2, x_join], [y_m3, y_m3], color='#7e22ce', linewidth=1.8, zorder=3))
    ax.add_line(Line2D([x_join, x_join], [y_m3, y_m1], color='#7e22ce', linewidth=1.8, zorder=3))
    draw_arrow(x_m + w_m / 2, y_m2, x_blend - w_blend / 2, y_m2, color='#7e22ce', lw=1.8)

    # Blend -> Threshold Diamond (x = 96.5, y = 22.0)
    x_d2b, w_d2b, h_d2b = 96.5, 21.0, 12.0
    draw_arrow(x_blend + w_blend / 2, y_m2, x_d2b - w_d2b / 2, y_m2, color='#7e22ce', lw=2.0)
    draw_diamond(x_d2b, y_m2, w_d2b, h_d2b, "Blended Score\n>= 2.3663?\n(normal_q99)", font_sz=8.8)

    # NO -> Dismiss
    draw_arrow(x_d2b, y_m2 - h_d2b / 2, x_d2b, 10.6)
    ax.text(x_d2b + 1.1, 13.3, "NO", ha='left', va='center', fontsize=8.8, fontweight='bold', color='#14532d', zorder=4)
    draw_box(x_d2b, 8.2, 22.0, 4.8, "DISMISS AS NORMAL\n(Safe Exit)", box_type='dismiss', font_sz=8.5)

    # YES -> Violence Alarm
    x_alarm, w_alarm, h_alarm = 131.5, 29.0, 17.5
    draw_arrow(x_d2b + w_d2b / 2, y_m2, x_alarm - w_alarm / 2, y_m2, color='#b91c1c', lw=2.2)
    ax.text(112.0, y_m2 + 1.1, "YES", ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#991b1b', zorder=4)

    draw_box(x_alarm, y_m2, w_alarm, h_alarm,
             "VIOLENCE / THREAT ALARM\n[Active Assault Detected]\n\n• 98.6% Catch (test14: 140/142)\n• 95.2% Catch (test31: 40/42)\n• 0/10 Confuser False Alarms",
             box_type='violence', font_sz=9.2)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=dpi, facecolor='#ffffff', edgecolor='none')
    plt.close()
    print('Render completed: ' + output_path)


if __name__ == '__main__':
    create_pipeline_diagram('assets/inference_pipeline.png', dpi=200)
