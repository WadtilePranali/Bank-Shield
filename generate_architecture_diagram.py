import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_architecture_diagram(output_path='bankshield_architecture_diagram.png'):
    # Canvas setup (16:9 ratio, ultra-crisp 300 DPI)
    fig, ax = plt.subplots(figsize=(20, 11), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    
    # Modern clean background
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
    add_text(50, 96.5, "BankShield: Enterprise AI Fraud Detection & Transaction Intelligence Architecture", fontsize=18, fontweight='bold', color='#0F172A')
    add_text(50, 93.8, "Full-Stack Microservices, Dual-Engine Machine Learning (XGBoost + TreeSHAP), and Decentralized Federated Learning", fontsize=11, color='#64748B')

    # =========================================================================
    # LEFT CONTAINER: REAL-TIME OPERATIONAL STACK (0 to 66)
    # =========================================================================
    add_card(2, 4, 63, 87, bg_color='#FFFFFF', border_color='#94A3B8', border_width=1.5, radius=1.5)
    
    # Section Header Banner
    add_card(3, 85.5, 61, 4.2, bg_color='#1E293B', border_color='#0F172A', radius=0.8)
    add_text(33.5, 87.6, "TIER 1 & 2: CLIENT PRESENTATION & APPLICATION ORCHESTRATION GATEWAY", fontsize=11, fontweight='bold', color='#FFFFFF')

    # --- 1. USER ROLES ---
    roles = [
        ("Customer", "Portal, Accounts, Cards\nAlerts, Self-Service Dispute", "#0284C7", "#E0F2FE"),
        ("Branch Manager", "Customer KYC, Accounts\nBranch Alerts, Multi-Export", "#0D9488", "#CCFBF1"),
        ("Fraud Analyst", "Alert Queue, Case Notes\nInvestigations, ML Predictions", "#E11D48", "#FFE4E6"),
        ("Super Admin", "Staff Governance, Audit Logs\nModule Config, OTP Enforced", "#4F46E5", "#EEF2FF")
    ]
    
    col_w = 14.2
    gap = 1.0
    start_x = 3.6
    for i, (title, sub, border_c, fill_c) in enumerate(roles):
        rx = start_x + i * (col_w + gap)
        add_card(rx, 75.8, col_w, 8.2, bg_color=fill_c, border_color=border_c, border_width=1.5, radius=0.8)
        add_text(rx + col_w/2, 81.8, title, fontsize=10.5, fontweight='bold', color=border_c)
        add_text(rx + col_w/2, 78.2, sub, fontsize=8, color='#334155', ha='center')

    # --- 2. FRONTEND SINGLE PAGE APP ---
    add_card(3.6, 68.2, 59.8, 5.8, bg_color='#F1F5F9', border_color='#3B82F6', border_width=1.5, radius=0.8)
    add_text(33.5, 71.8, "React 18 Single-Page Application (SPA)", fontsize=11, fontweight='bold', color='#1D4ED8')
    add_text(33.5, 69.8, "Vite • Tailwind CSS • Lucide Icons • Responsive Collapsible Rail • Real-Time Alert Badges • Light / Dark Modes", fontsize=8.5, color='#475569')

    # Connector down
    ax.annotate('', xy=(33.5, 62.5), xytext=(33.5, 68.0),
                arrowprops=dict(arrowstyle="->", color="#3B82F6", lw=2))

    # --- 3. NODE.JS & EXPRESS GATEWAY ---
    add_card(3.6, 44.5, 59.8, 17.5, bg_color='#F8FAFC', border_color='#2563EB', border_width=1.8, radius=1.0)
    add_card(5.0, 57.5, 57.0, 3.6, bg_color='#2563EB', border_color='#1D4ED8', radius=0.6)
    add_text(33.5, 59.3, "Node.js / Express.js Application Gateway & Security Orchestrator", fontsize=10.5, fontweight='bold', color='#FFFFFF')

    # Gateway Module Sub-Cards
    gw_modules = [
        ("JWT Authentication", "Rotating Access + Refresh Tokens\nZero-Trust Session Invalidation", "#38BDF8"),
        ("2FA Email OTP Verification", "Nodemailer SMTP Dispatch\nDev/Prod Fallback & Cooldown", "#10B981"),
        ("4-Tier RBAC Engine", "Granular Role-Permission Matrix\nRoute Guards & Staff Privacy", "#8B5CF6"),
        ("Asynchronous Report Engine", "PDF (Kit) • CSV (UTF-8 BOM)\nExcel (ExcelJS Auto-Filter)", "#F59E0B"),
        ("Socket.IO Real-Time Bus", "Sub-Second Alert Streaming\nLive Toast Broadcast to Analysts", "#EF4444")
    ]
    gw_w = 11.0
    gw_gap = 0.5
    gw_x = 4.6
    for i, (m_title, m_desc, m_color) in enumerate(gw_modules):
        gx = gw_x + i * (gw_w + gw_gap)
        add_card(gx, 45.8, gw_w, 10.5, bg_color='#FFFFFF', border_color=m_color, border_width=1.4, radius=0.6)
        add_text(gx + gw_w/2, 53.8, m_title, fontsize=8.5, fontweight='bold', color='#0F172A')
        add_text(gx + gw_w/2, 49.2, m_desc, fontsize=7.2, color='#475569')

    # --- 4. DATA PERSISTENCE & ML MICROSERVICE ---
    add_card(3, 5.5, 61, 37.0, bg_color='#F1F5F9', border_color='#64748B', border_width=1.4, radius=1.0)
    add_card(4.2, 38.5, 58.6, 3.2, bg_color='#334155', border_color='#1E293B', radius=0.6)
    add_text(33.5, 40.1, "TIER 3: DATA PERSISTENCE & INTELLIGENCE MICROSERVICES", fontsize=10.5, fontweight='bold', color='#FFFFFF')

    # Left: PostgreSQL
    add_card(4.5, 7.5, 17.5, 29.5, bg_color='#FFFFFF', border_color='#0284C7', border_width=1.5, radius=0.8)
    add_card(5.5, 32.5, 15.5, 3.2, bg_color='#0284C7', border_color='#0369A1', radius=0.5)
    add_text(13.25, 34.1, "PostgreSQL 16 Database", fontsize=9.5, fontweight='bold', color='#FFFFFF')
    
    db_items = [
        ("users & security_profiles", "Credentials, 2FA OTP, Roles"),
        ("accounts & cards", "Balances, Status, Limits"),
        ("transactions", "Amounts, Channels, Telemetry"),
        ("fraud_alerts", "Severity, Status, Risk Scores"),
        ("investigations & notes", "Case Files, Analyst Evidence"),
        ("audit_logs", "Immutable Event Trail"),
        ("reports & file_uploads", "Generated Export Artifacts")
    ]
    for i, (tbl, t_desc) in enumerate(db_items):
        ty = 29.5 - i * 3.3
        add_text(13.25, ty + 0.9, tbl, fontsize=8, fontweight='bold', color='#0F172A')
        add_text(13.25, ty - 0.2, t_desc, fontsize=6.8, color='#64748B')

    # Connection between Gateway and PostgreSQL
    ax.annotate('', xy=(13.25, 37.0), xytext=(13.25, 44.5),
                arrowprops=dict(arrowstyle="<->", color="#0284C7", lw=1.8))
    add_text(13.25, 42.5, "pg Pool", fontsize=7.5, fontweight='bold', color='#0284C7', bg_color='#FFFFFF')

    # Right: Python FastAPI ML Service
    add_card(23.5, 7.5, 39.5, 29.5, bg_color='#FFFFFF', border_color='#0D9488', border_width=1.6, radius=0.8)
    add_card(24.5, 32.5, 37.5, 3.2, bg_color='#0D9488', border_color='#0F766E', radius=0.5)
    add_text(43.25, 34.1, "Python FastAPI Machine Learning Microservice", fontsize=10, fontweight='bold', color='#FFFFFF')

    # ML Steps inside FastAPI
    ml_steps = [
        ("1. Dynamic Feature Pipeline", "Extracts 30+ features: amount velocity, ratio to 30d avg balance,\nnocturnal hour flags, cross-channel shifts, geo-velocity anomalies.", "#0D9488", "#F0FDFA"),
        ("2. Cost-Weighted XGBoost Engine", "Trained with scale_pos_weight on extreme class imbalance (<0.2% fraud).\nGenerates calibrated fraud risk probability in under 45ms.", "#2563EB", "#EFF6FF"),
        ("3. TreeSHAP Explainability Core", "Computes local Shapley additive attributions in real time.\nExposes top risk drivers for transparent regulatory compliance.", "#7C3AED", "#F5F3FF"),
        ("4. Automated Triage & Decision Engine", "Deterministic Risk Tiers: Low (Approve) • Medium (2FA Challenge)\nHigh/Critical (Hold/Freeze + Push WebSocket Alert to Analyst Drawer).", "#D97706", "#FFFBEB")
    ]
    for i, (s_title, s_desc, s_color, s_bg) in enumerate(ml_steps):
        sy = 26.5 - i * 6.0
        add_card(25.0, sy, 36.5, 5.2, bg_color=s_bg, border_color=s_color, border_width=1.3, radius=0.6)
        add_text(43.25, sy + 3.6, s_title, fontsize=8.8, fontweight='bold', color=s_color)
        add_text(43.25, sy + 1.6, s_desc, fontsize=7.2, color='#334155')

    # Connection between Gateway and FastAPI
    ax.annotate('', xy=(43.25, 37.0), xytext=(43.25, 44.5),
                arrowprops=dict(arrowstyle="<->", color="#0D9488", lw=2))
    add_text(43.25, 42.5, "Async REST / JSON", fontsize=7.5, fontweight='bold', color='#0D9488', bg_color='#FFFFFF')


    # =========================================================================
    # RIGHT CONTAINER: FEDERATED LEARNING PRIVACY LAYER (67 to 98)
    # =========================================================================
    add_card(67, 4, 31, 87, bg_color='#FFFFFF', border_color='#8B5CF6', border_width=1.8, radius=1.5)
    
    # Section Header Banner
    add_card(68, 85.5, 29, 4.2, bg_color='#5B21B6', border_color='#4C1D95', radius=0.8)
    add_text(82.5, 87.6, "TIER 4: FEDERATED LEARNING PRIVACY LAYER", fontsize=10.5, fontweight='bold', color='#FFFFFF')

    # Sub-Banner
    add_card(68.5, 79.5, 28, 4.8, bg_color='#EDE9FE', border_color='#8B5CF6', border_width=1.2, radius=0.6)
    add_text(82.5, 82.5, "Privacy-Preserving Multi-Bank Defense", fontsize=9.5, fontweight='bold', color='#5B21B6')
    add_text(82.5, 80.8, "Zero Customer Records Exchanged • DPDP & GDPR Compliant", fontsize=7.4, color='#6D28D9')

    # Flower Central Coordinator
    add_card(70, 67.5, 25, 9.5, bg_color='#7C3AED', border_color='#6D28D9', border_width=1.5, radius=0.8)
    add_text(82.5, 74.0, "Flower (flwr) Central Coordinator", fontsize=10, fontweight='bold', color='#FFFFFF')
    add_text(82.5, 71.0, "Bagging Weight Aggregator", fontsize=8.5, fontweight='bold', color='#DDD6FE')
    add_text(82.5, 69.0, "Gathers local tree parameters & produces global model", fontsize=7.2, color='#F5F3FF')

    # 3 Bank Nodes
    banks = [
        ("Bank A Node (Retail)", "Local Core DB • Private Fraud Cases\nLocal XGBoost Worker Instance", "#0284C7", "#F0F9FF"),
        ("Bank B Node (Commercial)", "Corporate Txns • Isolated Data Silo\nLocal XGBoost Worker Instance", "#059669", "#ECFDF5"),
        ("Bank C Node (Cooperative)", "Regional UPI • Branch Transactions\nLocal XGBoost Worker Instance", "#D97706", "#FFFBEB")
    ]
    
    bank_y_start = 53.0
    for i, (b_title, b_desc, b_border, b_bg) in enumerate(banks):
        by = bank_y_start - i * 11.5
        add_card(69.5, by, 26, 9.5, bg_color=b_bg, border_color=b_border, border_width=1.4, radius=0.8)
        add_text(82.5, by + 7.0, b_title, fontsize=9.2, fontweight='bold', color=b_border)
        add_text(82.5, by + 4.2, b_desc, fontsize=7.2, color='#334155')
        add_text(82.5, by + 1.8, "[SECURE] Raw Data Remains Inside Bank Boundary", fontsize=6.8, fontweight='bold', color='#64748B')

        # Arrow from Bank to Flower Coordinator
        ax.annotate('', xy=(78 + i*4.5, 67.5), xytext=(78 + i*4.5, by + 9.5),
                    arrowprops=dict(arrowstyle="->", color=b_border, lw=1.5, linestyle='--'))

    # Global Model Synthesis Card
    add_card(69.5, 8.5, 26, 8.0, bg_color='#1E1B4B', border_color='#4338CA', border_width=1.6, radius=0.8)
    add_text(82.5, 13.5, "Aggregated Global Ensemble Model (V2)", fontsize=9.5, fontweight='bold', color='#A5B4FC')
    add_text(82.5, 10.5, "Retains 99.6% predictive efficacy of centralized models\nEliminates single-point-of-failure data breaches", fontsize=7.2, color='#E0E7FF')

    # Arrow from Flower to Global Model
    ax.annotate('', xy=(82.5, 16.5), xytext=(82.5, 29.5),
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=2))
    add_text(85.5, 23.0, "Aggregated\nWeights", fontsize=7.5, fontweight='bold', color='#7C3AED')

    # Continuous Deployment Loop from Federated Global Model to FastAPI
    ax.annotate('', xy=(63.0, 22.0), xytext=(69.5, 12.5),
                arrowprops=dict(arrowstyle="->", color="#10B981", lw=2.2, connectionstyle="arc3,rad=-0.15"))
    add_text(65.5, 18.0, "Hot-Reload\nGlobal Model", fontsize=7.8, fontweight='bold', color='#059669', bg_color='#FFFFFF')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='#F8FAFC', bbox_inches='tight')
    plt.close()
    print(f"Architecture diagram generated successfully: {output_path}")

if __name__ == '__main__':
    create_architecture_diagram()
