import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_workflow_diagram(output_path='bankshield_workflow_diagram.png'):
    fig, ax = plt.subplots(figsize=(20, 11), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    
    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    def add_card(x, y, w, h, bg_color='#FFFFFF', border_color='#CBD5E1', border_width=1.5, radius=1.2, zorder=2):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.2,rounding_size={radius}",
            linewidth=border_width,
            edgecolor=border_color,
            facecolor=bg_color,
            zorder=zorder
        )
        ax.add_patch(rect)
        return rect

    def add_text(x, y, text, fontsize=10, fontweight='normal', color='#0F172A', ha='center', va='center', bg_color=None, zorder=5):
        bbox_props = dict(boxstyle='round,pad=0.2', facecolor=bg_color, edgecolor='none', alpha=0.9) if bg_color else None
        return ax.text(x, y, text, fontsize=fontsize, fontweight=fontweight, color=color, ha=ha, va=va, bbox=bbox_props, zorder=zorder, fontfamily='sans-serif')

    # =========================================================================
    # HEADER TITLE
    # =========================================================================
    add_text(50, 96.5, "BankShield: Integrated Fraud Detection & Federated Learning Workflow", fontsize=18, fontweight='bold', color='#0F172A')
    add_text(50, 93.8, "End-to-End Execution Flow: Sub-Second Transaction Triage alongside Decentralized Model Evolution", fontsize=11, color='#64748B')

    # =========================================================================
    # SECTION 1: REAL-TIME TRANSACTION SCORING & DECISION PIPELINE (Top Half)
    # =========================================================================
    add_card(2, 47, 96, 44.5, bg_color='#FFFFFF', border_color='#3B82F6', border_width=1.8, radius=1.2)
    
    # Section Header
    add_card(3.5, 87.2, 93, 3.4, bg_color='#1E40AF', border_color='#1D4ED8', radius=0.6)
    add_text(50, 88.9, "WORKFLOW PART A: REAL-TIME TRANSACTION INGESTION, ML SCORING & DECISION ENGINE (<110ms Latency)", fontsize=11, fontweight='bold', color='#FFFFFF')

    # Sequential Steps
    steps_a = [
        ("1. Transaction Ingestion", "Customer / Channel Event\nUPI • Cards • NetBanking\nAmount, Channel, Telemetry", "#0284C7", "#F0F9FF"),
        ("2. React 18 Frontend", "Axios HTTP Client\nJWT Access Token Attached\nForm / Drawer Input", "#0D9488", "#F0FDFA"),
        ("3. Node / Express Gateway", "JWT Verification & 2FA Check\nRate Limiting & Audit Logging\nRoutes to ML Service", "#2563EB", "#EFF6FF"),
        ("4. PostgreSQL Context", "Fetches 30-Day Baselines\nAvg Spending, Balances\nCustomer Spending History", "#4F46E5", "#EEF2FF"),
        ("5. FastAPI ML Service", "30+ Dynamic Features\nCost-Weighted XGBoost\nTreeSHAP Local Values", "#7C3AED", "#F5F3FF")
    ]

    sw = 12.8
    s_gap = 1.6
    sx = 3.6
    for i, (stitle, sdesc, sborder, sbg) in enumerate(steps_a):
        cur_x = sx + i * (sw + s_gap)
        add_card(cur_x, 62.0, sw, 22.0, bg_color=sbg, border_color=sborder, border_width=1.5, radius=0.8)
        add_card(cur_x + 0.8, 78.5, sw - 1.6, 3.8, bg_color=sborder, border_color=sborder, radius=0.5)
        add_text(cur_x + sw/2, 80.4, stitle, fontsize=8.8, fontweight='bold', color='#FFFFFF')
        add_text(cur_x + sw/2, 69.5, sdesc, fontsize=7.6, color='#334155')

        # Arrow between steps
        if i < len(steps_a) - 1:
            ax.annotate('', xy=(cur_x + sw + s_gap - 0.2, 73.0), xytext=(cur_x + sw + 0.2, 73.0),
                        arrowprops=dict(arrowstyle="->", color="#64748B", lw=2.0))

    # Connector from Step 5 to Decision Tiers
    step5_end_x = sx + 4 * (sw + s_gap) + sw
    add_card(step5_end_x + 2.0, 62.0, 20.8, 22.0, bg_color='#F8FAFC', border_color='#94A3B8', border_width=1.5, radius=0.8)
    add_text(step5_end_x + 12.4, 80.8, "Automated Triage Actions", fontsize=9.5, fontweight='bold', color='#0F172A')

    # 3 Decision Tiers inside
    decisions = [
        ("LOW RISK (P < 0.25)", "Instant Approval -> Payment Completed", "#059669", "#ECFDF5", 74.0),
        ("MEDIUM RISK (0.25-0.65)", "Step-up 2FA OTP Challenge Dispatched", "#D97706", "#FFFBEB", 68.0),
        ("HIGH/CRITICAL (P >= 0.65)", "Account Hold / Freeze + Analyst Alert", "#DC2626", "#FEF2F2", 62.0)
    ]
    for dtitle, ddesc, dborder, dbg, dy in decisions:
        add_card(step5_end_x + 3.0, dy, 18.8, 4.6, bg_color=dbg, border_color=dborder, border_width=1.3, radius=0.5)
        add_text(step5_end_x + 12.4, dy + 2.9, dtitle, fontsize=7.8, fontweight='bold', color=dborder)
        add_text(step5_end_x + 12.4, dy + 1.2, ddesc, fontsize=6.8, color='#334155')

    # Arrow from Step 5 into Decision Box
    ax.annotate('', xy=(step5_end_x + 2.0, 73.0), xytext=(step5_end_x, 73.0),
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=2.2))

    # High Risk Flow to Fraud Analyst Drawer
    add_card(step5_end_x + 2.0, 48.5, 20.8, 10.5, bg_color='#FFF1F2', border_color='#E11D48', border_width=1.5, radius=0.8)
    add_text(step5_end_x + 12.4, 56.5, "Fraud Analyst Workbench", fontsize=9.0, fontweight='bold', color='#BE123C')
    add_text(step5_end_x + 12.4, 52.5, "Socket.IO Toast -> Opens Drawer\nSHAP Waterfall Feature Breakdown\nAnalyst Investigation Notes & Verdict", fontsize=7.2, color='#4C0519')

    # Arrow from High Risk Tier to Analyst Drawer
    ax.annotate('', xy=(step5_end_x + 12.4, 59.0), xytext=(step5_end_x + 12.4, 62.0),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.8))


    # =========================================================================
    # SECTION 2: FEDERATED LEARNING DECENTRALIZED WORKFLOW (Bottom Half)
    # =========================================================================
    add_card(2, 4, 96, 40.5, bg_color='#FFFFFF', border_color='#7C3AED', border_width=1.8, radius=1.2)

    # Section Header
    add_card(3.5, 40.2, 93, 3.4, bg_color='#5B21B6', border_color='#4C1D95', radius=0.6)
    add_text(50, 41.9, "WORKFLOW PART B: DECENTRALIZED PRIVACY-PRESERVING FEDERATED LEARNING (FLOWER FRAMEWORK)", fontsize=11, fontweight='bold', color='#FFFFFF')

    # Step 1: Global Model V1
    add_card(4.5, 18.0, 14.5, 18.5, bg_color='#EDE9FE', border_color='#7C3AED', border_width=1.5, radius=0.8)
    add_card(5.5, 31.5, 12.5, 3.6, bg_color='#7C3AED', border_color='#6D28D9', radius=0.5)
    add_text(11.75, 33.3, "Global Model (V1)", fontsize=9.2, fontweight='bold', color='#FFFFFF')
    add_text(11.75, 24.5, "Baseline XGBoost Ensemble\nDistributed to all participating\nbanks for local initialization", fontsize=7.8, color='#4C1D95')

    # Arrow from V1 to Bank Nodes
    ax.annotate('', xy=(24.5, 27.0), xytext=(19.0, 27.0),
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=2.2))
    add_text(21.75, 29.0, "Broadcast", fontsize=7.5, fontweight='bold', color='#7C3AED')

    # Step 2: 3 Local Bank Training Nodes
    add_card(24.5, 8.5, 25.5, 28.5, bg_color='#F8FAFC', border_color='#94A3B8', border_width=1.4, radius=0.8)
    add_text(37.25, 34.5, "Decentralized Bank Nodes (Local Training)", fontsize=9.5, fontweight='bold', color='#0F172A')

    bank_cards = [
        ("Bank A (Retail Bank)", "Local Private Records -> Local XGBoost Fit", "#0284C7", "#F0F9FF", 28.0),
        ("Bank B (Commercial Bank)", "Local Private Records -> Local XGBoost Fit", "#059669", "#ECFDF5", 19.5),
        ("Bank C (Cooperative Bank)", "Local Private Records -> Local XGBoost Fit", "#D97706", "#FFFBEB", 11.0)
    ]
    for b_title, b_sub, b_border, b_bg, by in bank_cards:
        add_card(25.5, by, 23.5, 6.8, bg_color=b_bg, border_color=b_border, border_width=1.3, radius=0.5)
        add_text(37.25, by + 4.5, b_title, fontsize=8.4, fontweight='bold', color=b_border)
        add_text(37.25, by + 2.0, b_sub, fontsize=7.0, color='#334155')

    # Arrow from Banks to Coordinator
    ax.annotate('', xy=(56.0, 27.0), xytext=(50.0, 27.0),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=2.2))
    add_text(53.0, 29.5, "Weights Only\n(No Raw Data)", fontsize=7.2, fontweight='bold', color='#059669')

    # Step 3: Flower Coordinator
    add_card(56.0, 15.0, 18.0, 22.0, bg_color='#FAF5FF', border_color='#8B5CF6', border_width=1.6, radius=0.8)
    add_card(57.2, 32.0, 15.6, 3.8, bg_color='#8B5CF6', border_color='#7C3AED', radius=0.5)
    add_text(65.0, 33.9, "Flower Coordinator", fontsize=9.5, fontweight='bold', color='#FFFFFF')
    add_text(65.0, 23.5, "Bagging Weight Aggregator\nValidates parameter convergence\nSynthesizes global tree ensemble\nZero-knowledge aggregation", fontsize=7.6, color='#5B21B6')

    # Arrow from Coordinator to Updated Global Model
    ax.annotate('', xy=(80.0, 27.0), xytext=(74.0, 27.0),
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=2.2))

    # Step 4: Updated Global Model V2
    add_card(80.0, 18.0, 16.5, 18.5, bg_color='#1E1B4B', border_color='#4338CA', border_width=1.6, radius=0.8)
    add_card(81.2, 31.5, 14.1, 3.6, bg_color='#4338CA', border_color='#3730A3', radius=0.5)
    add_text(88.25, 33.3, "Global Model (V2)", fontsize=9.2, fontweight='bold', color='#FFFFFF')
    add_text(88.25, 24.5, "Updated Master Ensemble\n98.4% Acc • 97.2% Recall\nRobust to multi-bank\nfraud patterns & zero-day attacks", fontsize=7.6, color='#E0E7FF')

    # Feedback Loop arrow from Model V2 back to Real-Time FastAPI Engine in Top Half
    ax.annotate('', xy=(72.0, 62.0), xytext=(88.25, 36.5),
                arrowprops=dict(arrowstyle="->", color="#10B981", lw=2.4, connectionstyle="arc3,rad=-0.25"))
    add_text(84.0, 50.0, "Continuous Model\nHot-Reload to Inference", fontsize=8.0, fontweight='bold', color='#059669', bg_color='#FFFFFF')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='#F8FAFC', bbox_inches='tight')
    plt.close()
    print(f"Workflow diagram generated successfully: {output_path}")

if __name__ == '__main__':
    create_workflow_diagram()
