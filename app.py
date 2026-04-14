import io
import re
import zipfile
import tempfile
import unicodedata
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import streamlit as st
from numbers_parser import Document

# =========================================================
# Weeklyapp
# =========================================================
APP_VERSION = "2026-04-14_weeklyapp_fulltime_full_supported_v1"

st.set_page_config(page_title="Weeklyapp", layout="wide")
st.title("Weeklyapp")
st.caption(f"Version: {APP_VERSION}")

# =========================================================
# 定数
# =========================================================
POSITION_ORDER = ["GK", "CB", "SB", "MF", "SH", "FW", "Unknown"]

WEEK_PATTERNS = {
    "月〜土": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"],
    "火〜日": ["Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
}

BASE_METRICS = [
    "Distance_vsGame_pct",
    "HI_D_vsGame_pct",
    "SI_D_vsGame_pct",
    "Accel >2m/s/s(n)_vsGame_pct",
    "Decel>2m/s/s(n)_vsGame_pct",
    "HighAgility_vsGame_pct",
    "SPD_MX_vsGame_pct",
]

FINAL_METRICS = [
    "Distance_vsGame_pct",
    "HI_D_vsGame_pct",
    "SI_D_vsGame_pct",
    "Accel >2m/s/s(n)_vsGame_pct",
    "Decel>2m/s/s(n)_vsGame_pct",
    "HighAgility_vsGame_pct",
    "SPD_MX_vsGame_pct",
    "dis(m)/min_vsGame_pct_All",
    "dis(m)/min_vsGame_pct_MX",
    "High Agility/min(n/min)_vsGame_pct_All",
    "High Agility/min(n/min)_vsGame_pct_MX",
]

BOOKLET_POSITIONS = ["CB", "SB", "MF", "SH"]

METRIC_COLORS = {
    "Distance_vsGame_pct": "#66bb6a",
    "HI_D_vsGame_pct": "#9ccc65",
    "SI_D_vsGame_pct": "#4dd0e1",
    "Accel >2m/s/s(n)_vsGame_pct": "#ffffff",
    "Decel>2m/s/s(n)_vsGame_pct": "#ffffff",
    "HighAgility_vsGame_pct": "#ffee58",
    "SPD_MX_vsGame_pct": "#ffffff",
    "dis(m)/min_vsGame_pct_All": "#ef5350",
    "dis(m)/min_vsGame_pct_MX": "#f8bbd0",
    "High Agility/min(n/min)_vsGame_pct_All": "#ef5350",
    "High Agility/min(n/min)_vsGame_pct_MX": "#f8bbd0",
}

DISPLAY_NAMES = {
    "Distance_vsGame_pct": "Distance_vsGame_pct",
    "HI_D_vsGame_pct": "HI_D_vsGame_pct",
    "SI_D_vsGame_pct": "SI_D_vsGame_pct",
    "Accel >2m/s/s(n)_vsGame_pct": "Accel >2m/s/s(n)_vsGame_pct",
    "Decel>2m/s/s(n)_vsGame_pct": "Decel>2m/s/s(n)_vsGame_pct",
    "HighAgility_vsGame_pct": "HighAgility_vsGame_pct",
    "SPD_MX_vsGame_pct": "SPD_MX_vsGame_pct",
    "dis(m)/min_vsGame_pct_All": "dis(m)/min_vsGame_pct_All",
    "dis(m)/min_vsGame_pct_MX": "dis(m)/min_vsGame_pct_MX",
    "High Agility/min(n/min)_vsGame_pct_All": "High Agility/min(n/min)_vsGame_pct_All",
    "High Agility/min(n/min)_vsGame_pct_MX": "High Agility/min(n/min)_vsGame_pct_MX",
}

POINT_ALPHA = 0.28
LABEL_ALPHA = 0.18
POINT_SIZE = 18
LABEL_FONTSIZE = 7

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# 日本語フォント設定
# =========================================================
def setup_japanese_font():
    preferred_fonts = [
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAexGothic",
        "IPAGothic",
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "Yu Gothic",
        "Meiryo",
        "TakaoGothic",
    ]

    available = {f.name for f in fm.fontManager.ttflist}

    for font_name in preferred_fonts:
        if font_name in available:
            plt.rcParams["font.family"] = font_name
            return font_name

    fallback_paths = [
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/Library/Fonts/IPAexGothic.ttf",
    ]
    for p in fallback_paths:
        if Path(p).exists():
            try:
                fm.fontManager.addfont(p)
                prop = fm.FontProperties(fname=p)
                plt.rcParams["font.family"] = prop.get_name()
                return prop.get_name()
            except Exception:
                pass

    return None


SELECTED_FONT = setup_japanese_font()


# =========================================================
# ページ番号付与
# =========================================================
def add_page_number(fig, page_no):
    fig.text(
        0.5, 0.012,
        f"{page_no}",
        ha="center", va="bottom",
        fontsize=10,
        color="black"
    )


# =========================================================
# 文字正規化
# =========================================================
def nfkc(x):
    if pd.isna(x):
        return ""
    return unicodedata.normalize("NFKC", str(x))


def norm_colname(x):
    x = nfkc(x)
    x = x.replace("\u3000", " ")
    x = x.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    x = re.sub(r"[\u200b-\u200d\ufeff]", "", x)
    x = re.sub(r"\s+", "", x)
    return x.lower()


def metric_key(x):
    x = nfkc(x).lower()
    x = x.replace("\u3000", " ")
    x = re.sub(r"[\u200b-\u200d\ufeff]", "", x)
    x = re.sub(r"\s+", "", x)
    x = re.sub(r"[^a-z0-9]+", "", x)
    return x


def normalize_person_key(x):
    x = nfkc(x)
    x = x.replace("\u3000", " ")
    x = re.sub(r"[\u200b-\u200d\ufeff]", "", x)
    x = re.sub(r"\s+", "", x)
    return x.strip()


def normalize_session_name(x):
    x = nfkc(x)
    x = x.replace("\u3000", " ")
    x = re.sub(r"[\u200b-\u200d\ufeff]", "", x)
    x = x.strip().lower()
    x = re.sub(r"[\s_/\\()\[\]{}\-]+", "", x)
    return x


def normalize_position(x):
    s = norm_colname(x)
    mapping = {
        "gk": "GK",
        "cb": "CB",
        "sb": "SB",
        "mf": "MF",
        "sh": "SH",
        "fw": "FW",
    }
    return mapping.get(s, "Unknown")


def is_all_session(s):
    s_raw = nfkc(s)
    s_raw = s_raw.replace("\u3000", " ")
    s_raw = re.sub(r"[\u200b-\u200d\ufeff]", "", s_raw)
    s_raw = s_raw.strip().lower()

    s_norm = normalize_session_name(s)

    # ROUND ALL は All扱いしない
    if "roundall" in s_norm:
        return False

    # All系
    if s_norm == "all":
        return True
    if s_norm.startswith("all"):
        return True

    # Full系
    full_exact_raw = {
        "full time",
        "full",
        "フルタイム",
    }
    full_exact_norm = {
        "fulltime",
        "full",
        "フルタイム",
    }

    if s_raw in full_exact_raw:
        return True

    if s_norm in full_exact_norm:
        return True

    if s_norm.startswith("fulltime"):
        return True

    return False


def is_round_all_session(s):
    s = normalize_session_name(s)
    return "roundall" in s


def sanitize_filename(s):
    s = str(s)
    s = s.replace("/", "_").replace("\\", "_")
    s = re.sub(r"[^A-Za-z0-9._ -]", "_", s)
    s = re.sub(r"\s+", "_", s)
    return s


# =========================================================
# ファイル読み込み
# =========================================================
def read_csv_multi_encoding(uploaded_file):
    raw = uploaded_file.getvalue()
    for enc in ["utf-8-sig", "utf-8", "cp932"]:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception:
            pass
    raise ValueError("CSVの文字コードを判定できませんでした（utf-8-sig / utf-8 / cp932 を試行）")


def read_excel_file(uploaded_file):
    return pd.read_excel(io.BytesIO(uploaded_file.getvalue()))


def read_numbers_file(uploaded_file):
    raw = uploaded_file.getvalue()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".numbers") as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        doc = Document(tmp_path)
        if not doc.sheets:
            raise ValueError("Numbersファイルにシートがありません")
        sheet = doc.sheets[0]
        if not sheet.tables:
            raise ValueError("Numbersファイルにテーブルがありません")
        table = sheet.tables[0]
        rows = list(table.rows(values_only=True))
        if not rows:
            raise ValueError("Numbersテーブルにデータがありません")
        header = rows[0]
        data = rows[1:] if len(rows) > 1 else []
        return pd.DataFrame(data, columns=header)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def read_any_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return read_csv_multi_encoding(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return read_excel_file(uploaded_file)
    if name.endswith(".numbers"):
        return read_numbers_file(uploaded_file)
    raise ValueError("対応していないファイル形式です（csv / xlsx / xls / numbers）")


# =========================================================
# 列検出
# =========================================================
def build_normalized_colmap(df):
    return {norm_colname(c): c for c in df.columns}


def build_metric_key_colmap(df):
    return {metric_key(c): c for c in df.columns}


def find_first_col(colmap, candidates):
    for cand in candidates:
        nc = norm_colname(cand)

        for k, v in colmap.items():
            if k == nc:
                return v

        for k, v in colmap.items():
            if nc in k or k in nc:
                return v

    return None


def detect_required_columns(df):
    colmap = build_normalized_colmap(df)

    name_col = find_first_col(colmap, [
        "Name", "名前", "Player", "選手", "選手名", "氏名"
    ])
    pos_col = find_first_col(colmap, [
        "Position", "Pos", "ポジション"
    ])
    session_col = find_first_col(colmap, [
        "Session", "セッション", "Menu", "メニュー"
    ])

    required = {
        "player": name_col,
        "position": pos_col,
        "session": session_col,
    }
    return required


def find_metric_col(metric_colmap, aliases):
    alias_keys = [metric_key(a) for a in aliases]

    for ak in alias_keys:
        if ak in metric_colmap:
            return metric_colmap[ak]

    for ak in alias_keys:
        for k, v in metric_colmap.items():
            if ak in k or k in ak:
                return v

    return None


def detect_metric_columns(df):
    metric_colmap = build_metric_key_colmap(df)

    candidate_map = {
        "Distance_vsGame_pct": [
            "Distance_vsGame_pct",
            "Distance vsgame pct",
            "distance_vsgame_pct",
        ],
        "HI_D_vsGame_pct": [
            "HI_D_vsGame_pct",
            "HI D vsGame pct",
            "hi_d_vsgame_pct",
            "hid_vsgame_pct",
        ],
        "SI_D_vsGame_pct": [
            "SI_D_vsGame_pct",
            "SI D vsGame pct",
            "si_d_vsgame_pct",
            "sid_vsgame_pct",
        ],
        "Accel >2m/s/s(n)_vsGame_pct": [
            "Accel >2m/s/s(n)_vsGame_pct",
            "Accel>2m/s/s(n)_vsGame_pct",
            "Accel >2m/s^2(n)_vsGame_pct",
            "Accel>2m/s^2(n)_vsGame_pct",
            "Accel >2m/s/s_vsGame_pct",
            "Accel_vsGame_pct",
            "Accel",
        ],
        "Decel>2m/s/s(n)_vsGame_pct": [
            "Decel>2m/s/s(n)_vsGame_pct",
            "Decel >2m/s/s(n)_vsGame_pct",
            "Decel>2m/s^2(n)_vsGame_pct",
            "Decel >2m/s^2(n)_vsGame_pct",
            "Decel >2m/s/s_vsGame_pct",
            "Decel_vsGame_pct",
            "Decel",
        ],
        "HighAgility_vsGame_pct": [
            "HighAgility_vsGame_pct",
            "High Agility_vsGame_pct",
            "High Agility vsGame pct",
        ],
        "SPD_MX_vsGame_pct": [
            "SPD_MX_vsGame_pct",
            "SPD MX_vsGame_pct",
            "SPDMX_vsGame_pct",
            "Max Speed_vsGame_pct",
        ],
        "dis(m)/min_vsGame_pct": [
            "dis(m)/min_vsGame_pct",
            "dis(m) / min_vsGame_pct",
            "distance/min_vsGame_pct",
            "Distance/min_vsGame_pct",
            "dis per min vsGame pct",
        ],
        "High Agility/min(n/min)_vsGame_pct": [
            "High Agility/min(n/min)_vsGame_pct",
            "HighAgility/min(n/min)_vsGame_pct",
            "High Agility min(n/min)_vsGame_pct",
            "High Agility/min_vsGame_pct",
            "HighAgility/min_vsGame_pct",
            "High Agility / min_vsGame_pct",
            "High Agility/min vsGame pct",
        ],
    }

    result = {}
    for logical_name, aliases in candidate_map.items():
        result[logical_name] = find_metric_col(metric_colmap, aliases)

    return result


# =========================================================
# 数値変換
# =========================================================
def to_numeric_series(s):
    return pd.to_numeric(s, errors="coerce")


def first_valid_numeric(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return np.nan
    return float(s.iloc[0])


def max_value_and_session(df, value_col, raw_session_col):
    if value_col not in df.columns or raw_session_col not in df.columns:
        return np.nan, ""

    tmp = df[[value_col, raw_session_col]].copy()
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce")
    tmp = tmp.dropna(subset=[value_col])

    if len(tmp) == 0:
        return np.nan, ""

    idx = tmp[value_col].idxmax()
    max_val = float(tmp.loc[idx, value_col])
    session_name = str(tmp.loc[idx, raw_session_col]) if pd.notna(tmp.loc[idx, raw_session_col]) else ""
    return max_val, session_name


# =========================================================
# 日次集計
# =========================================================
def summarize_one_day(df_raw, weekday):
    df = df_raw.copy()

    required = detect_required_columns(df)
    missing_required = [k for k, v in required.items() if v is None]
    if missing_required:
        jp = {
            "player": "選手名列",
            "position": "ポジション列",
            "session": "セッション列",
        }
        missing_jp = [jp[x] for x in missing_required]
        raise ValueError("必須列不足: " + ", ".join(missing_jp))

    metric_cols = detect_metric_columns(df)

    df["player_name"] = df[required["player"]].apply(normalize_person_key)
    df["position_norm"] = df[required["position"]].apply(normalize_position)
    df["session_norm"] = df[required["session"]].apply(normalize_session_name)
    df["session_raw"] = df[required["session"]].astype(str)

    for logical_name, real_col in metric_cols.items():
        if real_col is not None:
            df[logical_name] = to_numeric_series(df[real_col])
        else:
            df[logical_name] = np.nan

    out_rows = []

    for player_name, g in df.groupby("player_name", dropna=False):
        if str(player_name).strip() == "":
            continue

        position = "Unknown"
        pos_vals = g["position_norm"].dropna().tolist()
        if len(pos_vals) > 0:
            position = pos_vals[0]

        row = {
            "weekday": weekday,
            "player_name": player_name,
            "position": position,
        }

        g_all = g[g["session_norm"].apply(is_all_session)].copy()
        g_normal = g[
            (~g["session_norm"].apply(is_all_session)) &
            (~g["session_norm"].apply(is_round_all_session))
        ].copy()

        for metric in BASE_METRICS:
            if len(g_all) > 0 and metric in g_all.columns:
                row[metric] = first_valid_numeric(g_all[metric])
            else:
                row[metric] = np.nan

        if len(g_all) > 0:
            row["dis(m)/min_vsGame_pct_All"] = first_valid_numeric(g_all["dis(m)/min_vsGame_pct"])
            row["High Agility/min(n/min)_vsGame_pct_All"] = first_valid_numeric(
                g_all["High Agility/min(n/min)_vsGame_pct"]
            )
        else:
            row["dis(m)/min_vsGame_pct_All"] = np.nan
            row["High Agility/min(n/min)_vsGame_pct_All"] = np.nan

        mx_dis_val, mx_dis_session = max_value_and_session(
            g_normal,
            "dis(m)/min_vsGame_pct",
            "session_raw"
        )
        row["dis(m)/min_vsGame_pct_MX"] = mx_dis_val
        row["dis(m)/min_vsGame_pct_MX_session"] = mx_dis_session

        mx_ha_min_val, mx_ha_min_session = max_value_and_session(
            g_normal,
            "High Agility/min(n/min)_vsGame_pct",
            "session_raw"
        )
        row["High Agility/min(n/min)_vsGame_pct_MX"] = mx_ha_min_val
        row["High Agility/min(n/min)_vsGame_pct_MX_session"] = mx_ha_min_session

        out_rows.append(row)

    return pd.DataFrame(out_rows), required, metric_cols


# =========================================================
# 統計量
# =========================================================
def build_stats_table(df, metric, weekdays, group_type="all", group_name="all"):
    rows = []
    for wd in weekdays:
        vals = pd.to_numeric(df.loc[df["weekday"] == wd, metric], errors="coerce").dropna()

        if len(vals) == 0:
            rows.append({
                "metric": metric,
                "group_type": group_type,
                "group_name": group_name,
                "weekday": wd,
                "n": 0,
                "min": np.nan,
                "q1": np.nan,
                "median": np.nan,
                "q3": np.nan,
                "max": np.nan,
            })
        else:
            rows.append({
                "metric": metric,
                "group_type": group_type,
                "group_name": group_name,
                "weekday": wd,
                "n": int(vals.count()),
                "min": float(vals.min()),
                "q1": float(vals.quantile(0.25)),
                "median": float(vals.median()),
                "q3": float(vals.quantile(0.75)),
                "max": float(vals.max()),
            })
    return pd.DataFrame(rows)


# =========================================================
# 軸範囲
# =========================================================
def nice_step(max_abs_value):
    if max_abs_value <= 100:
        return 20
    if max_abs_value <= 200:
        return 20
    if max_abs_value <= 400:
        return 50
    if max_abs_value <= 1000:
        return 100
    if max_abs_value <= 5000:
        return 500
    return 1000


def compute_ylim(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return 0, 100

    raw_min = float(s.min())
    raw_max = float(s.max())

    ymin = min(0, raw_min)
    ymax = max(100, raw_max)

    step = nice_step(max(abs(ymin), abs(ymax)))
    ymin = step * np.floor((ymin - 3) / step)
    ymax = step * np.ceil((ymax + 3) / step)

    if ymin == ymax:
        ymax = ymin + 100

    return ymin, ymax


# =========================================================
# 空グラフ
# =========================================================
def plot_empty_page(title, message="表示できるデータがありません", figsize=(10, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.text(
        0.5, 0.55, title,
        ha="center", va="center",
        fontsize=16, fontweight="bold",
        transform=ax.transAxes
    )
    ax.text(
        0.5, 0.42, message,
        ha="center", va="center",
        fontsize=12,
        transform=ax.transAxes
    )
    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    return fig


# =========================================================
# 箱ひげ図
# =========================================================
def plot_metric_boxplot(df_plot, metric, weekdays, title):
    df_plot = df_plot.copy()

    if metric not in df_plot.columns:
        return plot_empty_page(title, message=f"{metric} 列が見つかりません")

    fig, ax = plt.subplots(figsize=(10, 6))

    data = []
    labels = []
    per_day_names = []
    any_data = False

    for wd in weekdays:
        sub = df_plot[df_plot["weekday"] == wd].copy()
        vals = pd.to_numeric(sub[metric], errors="coerce")
        arr = vals.dropna().values
        data.append(arr)
        labels.append(wd)
        valid = sub.loc[vals.notna(), ["player_name", metric]].copy()
        per_day_names.append(valid)
        if len(arr) > 0:
            any_data = True

    if not any_data:
        plt.close(fig)
        return plot_empty_page(title, message="この条件では有効な数値データがありません")

    try:
        box = ax.boxplot(
            data,
            tick_labels=labels,
            patch_artist=True,
            widths=0.55,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.8),
            whiskerprops=dict(color="black", linewidth=1.2),
            capprops=dict(color="black", linewidth=1.2),
            boxprops=dict(color="black", linewidth=1.2),
        )
    except TypeError:
        box = ax.boxplot(
            data,
            labels=labels,
            patch_artist=True,
            widths=0.55,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.8),
            whiskerprops=dict(color="black", linewidth=1.2),
            capprops=dict(color="black", linewidth=1.2),
            boxprops=dict(color="black", linewidth=1.2),
        )

    facecolor = METRIC_COLORS.get(metric, "#90caf9")
    for patch in box["boxes"]:
        patch.set_facecolor(facecolor)
        patch.set_edgecolor("black")
        patch.set_alpha(0.95)

    rng = np.random.default_rng(42)
    for i, valid in enumerate(per_day_names, start=1):
        if len(valid) == 0:
            continue

        y = pd.to_numeric(valid[metric], errors="coerce").values
        y = y[~np.isnan(y)]
        if len(y) == 0:
            continue

        x = rng.normal(loc=i, scale=0.04, size=len(y))
        ax.scatter(x, y, s=POINT_SIZE, alpha=POINT_ALPHA)

        valid_names = valid.loc[pd.to_numeric(valid[metric], errors="coerce").notna(), "player_name"].tolist()
        for xx, yy, name in zip(x, y, valid_names):
            ax.text(
                xx + 0.01, yy, str(name),
                fontsize=LABEL_FONTSIZE,
                alpha=LABEL_ALPHA,
                va="center"
            )

    for i, arr in enumerate(data, start=1):
        arr = pd.Series(arr).dropna()
        if len(arr) == 0:
            continue

        med = float(np.median(arr))
        ax.text(
            i, med, f"{med:.1f}",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold"
        )

    ymin, ymax = compute_ylim(df_plot[metric])
    ax.set_ylim(ymin, ymax)
    ax.set_title(title)
    ax.set_xlabel("曜日")
    ax.set_ylabel("vsGame_pct")
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    return fig


# =========================================================
# 統計表つき1ページ
# =========================================================
def plot_metric_page_with_stats(df_plot, metric, weekdays, title, group_type="all", group_name="all"):
    if metric not in df_plot.columns:
        return plot_empty_page(
            title,
            message=f"{metric} 列が見つかりません",
            figsize=(11.69, 8.27)
        )

    fig = plt.figure(figsize=(11.69, 8.27))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[3.3, 1.5])

    ax = fig.add_subplot(gs[0, 0])

    data = []
    labels = []
    per_day_names = []
    any_data = False

    for wd in weekdays:
        sub = df_plot[df_plot["weekday"] == wd].copy()
        vals = pd.to_numeric(sub[metric], errors="coerce")
        arr = vals.dropna().values
        data.append(arr)
        labels.append(wd)
        valid = sub.loc[vals.notna(), ["player_name", metric]].copy()
        per_day_names.append(valid)
        if len(arr) > 0:
            any_data = True

    if any_data:
        try:
            box = ax.boxplot(
                data,
                tick_labels=labels,
                patch_artist=True,
                widths=0.55,
                showfliers=False,
                medianprops=dict(color="black", linewidth=1.8),
                whiskerprops=dict(color="black", linewidth=1.2),
                capprops=dict(color="black", linewidth=1.2),
                boxprops=dict(color="black", linewidth=1.2),
            )
        except TypeError:
            box = ax.boxplot(
                data,
                labels=labels,
                patch_artist=True,
                widths=0.55,
                showfliers=False,
                medianprops=dict(color="black", linewidth=1.8),
                whiskerprops=dict(color="black", linewidth=1.2),
                capprops=dict(color="black", linewidth=1.2),
                boxprops=dict(color="black", linewidth=1.2),
            )

        facecolor = METRIC_COLORS.get(metric, "#90caf9")
        for patch in box["boxes"]:
            patch.set_facecolor(facecolor)
            patch.set_edgecolor("black")
            patch.set_alpha(0.95)

        rng = np.random.default_rng(42)
        for i, valid in enumerate(per_day_names, start=1):
            if len(valid) == 0:
                continue

            y = pd.to_numeric(valid[metric], errors="coerce").values
            y = y[~np.isnan(y)]
            if len(y) == 0:
                continue

            x = rng.normal(loc=i, scale=0.04, size=len(y))
            ax.scatter(x, y, s=POINT_SIZE, alpha=POINT_ALPHA)

            valid_names = valid.loc[pd.to_numeric(valid[metric], errors="coerce").notna(), "player_name"].tolist()
            for xx, yy, name in zip(x, y, valid_names):
                ax.text(
                    xx + 0.01, yy, str(name),
                    fontsize=LABEL_FONTSIZE,
                    alpha=LABEL_ALPHA,
                    va="center"
                )

        for i, arr in enumerate(data, start=1):
            arr = pd.Series(arr).dropna()
            if len(arr) == 0:
                continue

            med = float(np.median(arr))
            ax.text(
                i, med, f"{med:.1f}",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold"
            )

        ymin, ymax = compute_ylim(df_plot[metric])
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("曜日")
        ax.set_ylabel("vsGame_pct")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "この条件では有効な数値データがありません", ha="center", va="center", fontsize=13)

    ax.set_title(title, fontsize=15, fontweight="bold")

    ax_tbl = fig.add_subplot(gs[1, 0])
    ax_tbl.axis("off")

    stats_df = build_stats_table(
        df_plot, metric, weekdays,
        group_type=group_type, group_name=group_name
    ).copy()

    table_df = stats_df[["weekday", "n", "min", "q1", "median", "q3", "max"]].copy()
    for c in ["min", "q1", "median", "q3", "max"]:
        table_df[c] = table_df[c].apply(lambda x: "" if pd.isna(x) else f"{x:.1f}")

    table = ax_tbl.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#eaeaea")

    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    return fig


# =========================================================
# 目次作成
# =========================================================
def build_booklet_toc_lines():
    lines = []

    lines.append("【All】")
    for metric in FINAL_METRICS:
        lines.append(f"{DISPLAY_NAMES[metric]} | All")

    for metric in FINAL_METRICS:
        lines.append(f"【{DISPLAY_NAMES[metric]}】")
        for pos in BOOKLET_POSITIONS:
            lines.append(f"{DISPLAY_NAMES[metric]} | {pos}")

    return lines


def add_toc_pages_to_list(fig_list):
    raw_lines = build_booklet_toc_lines()
    lines_per_page = 26

    toc_pages = 1
    while True:
        page_no_start = 1 + toc_pages + 1
        numbered_lines = []
        page_no = page_no_start

        numbered_lines.append("【All】")
        for metric in FINAL_METRICS:
            numbered_lines.append(f"{DISPLAY_NAMES[metric]} | All  .......  p.{page_no}")
            page_no += 1

        for metric in FINAL_METRICS:
            numbered_lines.append(f"【{DISPLAY_NAMES[metric]}】")
            for pos in BOOKLET_POSITIONS:
                numbered_lines.append(f"{DISPLAY_NAMES[metric]} | {pos}  .......  p.{page_no}")
                page_no += 1

        needed_pages = max(1, int(np.ceil(len(numbered_lines) / lines_per_page)))
        if needed_pages == toc_pages:
            break
        toc_pages = needed_pages

    chunks = [numbered_lines[i:i + lines_per_page] for i in range(0, len(numbered_lines), lines_per_page)]

    for idx, chunk in enumerate(chunks, start=1):
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")

        title = "Table of Contents" if len(chunks) == 1 else f"Table of Contents ({idx}/{len(chunks)})"
        ax.text(
            0.5, 0.95, title,
            ha="center", va="top",
            fontsize=22, fontweight="bold",
            transform=ax.transAxes
        )

        start_y = 0.88
        line_gap = 0.031

        for i, line in enumerate(chunk):
            y = start_y - i * line_gap
            ax.text(
                0.08, y, line,
                ha="left", va="top",
                fontsize=11,
                transform=ax.transAxes
            )

        fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
        fig_list.append(fig)


# =========================================================
# PNG変換
# =========================================================
def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


# =========================================================
# ZIP出力
# =========================================================
def make_output_zip(full_df, weekdays, include_unknown):
    zip_buffer = io.BytesIO()
    stats_all_list = []

    export_positions = POSITION_ORDER[:] if include_unknown else [p for p in POSITION_ORDER if p != "Unknown"]

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, metric in enumerate(FINAL_METRICS, start=1):
            fig_all = plot_metric_boxplot(
                full_df,
                metric,
                weekdays,
                title=f"{DISPLAY_NAMES[metric]} | All"
            )
            png_all = fig_to_png_bytes(fig_all)
            plt.close(fig_all)

            fname_all = f"{idx:02d}_{sanitize_filename(metric)}_all.png"
            zf.writestr(fname_all, png_all)

            stats_df = build_stats_table(
                full_df, metric, weekdays,
                group_type="all", group_name="all"
            )
            stats_all_list.append(stats_df)

            for pos in export_positions:
                sub = full_df[full_df["position"] == pos].copy()
                if len(sub) == 0:
                    continue

                fig_pos = plot_metric_boxplot(
                    sub,
                    metric,
                    weekdays,
                    title=f"{DISPLAY_NAMES[metric]} | {pos}"
                )
                png_pos = fig_to_png_bytes(fig_pos)
                plt.close(fig_pos)

                fname_pos = f"{idx:02d}_{sanitize_filename(metric)}_{sanitize_filename(pos)}.png"
                zf.writestr(fname_pos, png_pos)

                stats_pos = build_stats_table(
                    sub, metric, weekdays,
                    group_type="position", group_name=pos
                )
                stats_all_list.append(stats_pos)

        if stats_all_list:
            stats_out = pd.concat(stats_all_list, ignore_index=True)
        else:
            stats_out = pd.DataFrame(columns=[
                "metric", "group_type", "group_name", "weekday",
                "n", "min", "q1", "median", "q3", "max"
            ])

        csv_bytes = stats_out.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        zf.writestr("weekly_stats.csv", csv_bytes)

        mx_trace_cols = [
            "weekday",
            "player_name",
            "position",
            "dis(m)/min_vsGame_pct_MX",
            "dis(m)/min_vsGame_pct_MX_session",
            "High Agility/min(n/min)_vsGame_pct_MX",
            "High Agility/min(n/min)_vsGame_pct_MX_session",
        ]
        mx_trace_df = full_df[[c for c in mx_trace_cols if c in full_df.columns]].copy()
        mx_trace_bytes = mx_trace_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        zf.writestr("weekly_mx_session_trace.csv", mx_trace_bytes)

    zip_buffer.seek(0)
    return zip_buffer.getvalue()


# =========================================================
# 統計表付き冊子PDF + 目次 + ページ番号
# =========================================================
def make_booklet_pdf_with_stats_and_toc(full_df, weekdays):
    pdf_buffer = io.BytesIO()
    fig_list = []

    fig_cover, ax_cover = plt.subplots(figsize=(11.69, 8.27))
    ax_cover.axis("off")
    ax_cover.text(
        0.5, 0.72, "Weeklyapp Graph Booklet",
        ha="center", va="center",
        fontsize=24, fontweight="bold",
        transform=ax_cover.transAxes
    )
    ax_cover.text(
        0.5, 0.60, "with Statistics Table + Table of Contents",
        ha="center", va="center",
        fontsize=16,
        transform=ax_cover.transAxes
    )
    ax_cover.text(
        0.5, 0.48, f"Version: {APP_VERSION}",
        ha="center", va="center",
        fontsize=12,
        transform=ax_cover.transAxes
    )
    ax_cover.text(
        0.5, 0.39, "Order: All metrics -> Position metrics (CB, SB, MF, SH)",
        ha="center", va="center",
        fontsize=12,
        transform=ax_cover.transAxes
    )
    ax_cover.text(
        0.5, 0.31, f"Weekdays: {' / '.join(weekdays)}",
        ha="center", va="center",
        fontsize=12,
        transform=ax_cover.transAxes
    )
    fig_cover.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    fig_list.append(fig_cover)

    add_toc_pages_to_list(fig_list)

    for metric in FINAL_METRICS:
        fig = plot_metric_page_with_stats(
            full_df,
            metric,
            weekdays,
            title=f"{DISPLAY_NAMES[metric]} | All",
            group_type="all",
            group_name="all"
        )
        fig_list.append(fig)

    for metric in FINAL_METRICS:
        for pos in BOOKLET_POSITIONS:
            sub = full_df[full_df["position"] == pos].copy()

            if len(sub) == 0:
                fig = plot_empty_page(
                    f"{DISPLAY_NAMES[metric]} | {pos}",
                    message=f"{pos} のデータがありません",
                    figsize=(11.69, 8.27)
                )
            else:
                fig = plot_metric_page_with_stats(
                    sub,
                    metric,
                    weekdays,
                    title=f"{DISPLAY_NAMES[metric]} | {pos}",
                    group_type="position",
                    group_name=pos
                )

            fig_list.append(fig)

    with PdfPages(pdf_buffer) as pdf:
        for page_no, fig in enumerate(fig_list, start=1):
            add_page_number(fig, page_no)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


# =========================================================
# UI
# =========================================================
with st.sidebar:
    st.header("設定")
    week_pattern_name = st.radio("週構成", list(WEEK_PATTERNS.keys()), index=0)
    weekdays = WEEK_PATTERNS[week_pattern_name]
    include_unknown = st.checkbox("ポジション別に Unknown を含める", value=True)
    show_debug = st.checkbox("デバッグ情報を表示", value=False)

st.subheader("曜日ごとのファイルアップロード")

uploaded_files = {}
cols = st.columns(len(weekdays))
for col, wd in zip(cols, weekdays):
    with col:
        uploaded_files[wd] = st.file_uploader(
            f"{wd}",
            type=["csv", "xlsx", "xls", "numbers"],
            key=f"uploader_{wd}"
        )

run = st.button("集計して表示", type="primary")

# =========================================================
# 実行
# =========================================================
if run:
    day_results = []
    import_summaries = []
    debug_tables = []

    for wd in weekdays:
        file = uploaded_files.get(wd)

        if file is None:
            import_summaries.append({
                "weekday": wd,
                "status": "未読込",
                "file_name": "",
                "rows": 0,
                "detected_columns": "",
                "players_used": 0,
                "error": "",
            })
            continue

        try:
            df_raw = read_any_file(file)

            required_cols = detect_required_columns(df_raw)
            metric_cols = detect_metric_columns(df_raw)

            if show_debug:
                tmp_debug = df_raw.copy()
                session_sample = []
                session_norm_sample = []
                if required_cols.get("session") is not None:
                    tmp_debug["session_norm_debug"] = tmp_debug[required_cols["session"]].apply(normalize_session_name)
                    session_sample = tmp_debug[required_cols["session"]].astype(str).head(30).tolist()
                    session_norm_sample = tmp_debug["session_norm_debug"].astype(str).head(30).tolist()

                debug_tables.append({
                    "weekday": wd,
                    "file_name": file.name,
                    "columns": list(df_raw.columns),
                    "session_sample": session_sample,
                    "session_norm_sample": session_norm_sample,
                    "metric_cols": {k: v for k, v in metric_cols.items()},
                })

            day_df, required_cols, metric_cols = summarize_one_day(df_raw, wd)
            day_results.append(day_df)

            detected_summary = {
                "player": required_cols.get("player"),
                "position": required_cols.get("position"),
                "session": required_cols.get("session"),
            }
            detected_summary.update(metric_cols)

            import_summaries.append({
                "weekday": wd,
                "status": "読込済",
                "file_name": file.name,
                "rows": len(df_raw),
                "detected_columns": ", ".join([f"{k}:{v}" for k, v in detected_summary.items() if v is not None]),
                "players_used": len(day_df),
                "error": "",
            })

        except Exception as e:
            import_summaries.append({
                "weekday": wd,
                "status": "読込エラー",
                "file_name": file.name if file is not None else "",
                "rows": 0,
                "detected_columns": "",
                "players_used": 0,
                "error": str(e),
            })

    summary_df = pd.DataFrame(import_summaries)

    st.subheader("読込結果")
    st.dataframe(summary_df, use_container_width=True)

    if SELECTED_FONT:
        st.caption(f"使用フォント: {SELECTED_FONT}")
    else:
        st.warning("日本語フォントを自動検出できませんでした。豆腐が出る場合は IPAexGothic か Noto Sans JP を mac に入れて再起動してください。")

    if show_debug and len(debug_tables) > 0:
        st.subheader("デバッグ情報")
        for d in debug_tables:
            st.markdown(f"#### {d['weekday']} | {d['file_name']}")
            st.write("columns:", d["columns"])
            st.write("session sample:", d["session_sample"])
            st.write("session_norm sample:", d["session_norm_sample"])
            st.write("metric_cols:", d["metric_cols"])

    if len(day_results) == 0:
        st.warning("読込成功したデータがありません。")
        st.stop()

    full_df = pd.concat(day_results, ignore_index=True)

    if len(full_df) == 0:
        st.warning("集計後データが空です。")
        st.stop()

    full_df["weekday"] = pd.Categorical(full_df["weekday"], categories=weekdays, ordered=True)
    full_df = full_df.sort_values(["weekday", "position", "player_name"]).reset_index(drop=True)

    st.subheader("日次集計データ")
    st.dataframe(full_df, use_container_width=True)

    st.subheader("MX採用元Session確認")
    mx_trace_cols = [
        "weekday",
        "player_name",
        "position",
        "dis(m)/min_vsGame_pct_MX",
        "dis(m)/min_vsGame_pct_MX_session",
        "High Agility/min(n/min)_vsGame_pct_MX",
        "High Agility/min(n/min)_vsGame_pct_MX_session",
    ]
    mx_trace_df = full_df[[c for c in mx_trace_cols if c in full_df.columns]].copy()
    st.dataframe(mx_trace_df, use_container_width=True)

    zip_bytes = make_output_zip(full_df, weekdays, include_unknown)
    booklet_pdf_bytes = make_booklet_pdf_with_stats_and_toc(full_df, weekdays)

    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        st.download_button(
            label="ページ番号付き目次統計表冊子PDFをダウンロード",
            data=booklet_pdf_bytes,
            file_name="weeklyapp_graph_booklet_with_stats_toc_pagenum.pdf",
            mime="application/pdf"
        )

    with col_dl2:
        st.download_button(
            label="PNG + 統計CSV を ZIP でダウンロード",
            data=zip_bytes,
            file_name="weeklyapp_outputs.zip",
            mime="application/zip"
        )

    st.info("冊子PDFの順番は『表紙 → 目次 → All の全指標 → 各指標の CB → SB → MF → SH』で、各ページ下中央にページ番号が入ります。")

    st.subheader("グラフ表示")

    metric_tabs = st.tabs([DISPLAY_NAMES[m] for m in FINAL_METRICS])

    visible_positions = POSITION_ORDER[:] if include_unknown else [p for p in POSITION_ORDER if p != "Unknown"]

    for metric_tab, metric in zip(metric_tabs, FINAL_METRICS):
        with metric_tab:
            st.markdown(f"### {DISPLAY_NAMES[metric]}")

            inner_tab_names = ["All"] + [p for p in visible_positions if len(full_df[full_df["position"] == p]) > 0]
            inner_tabs = st.tabs(inner_tab_names)

            with inner_tabs[0]:
                fig_all = plot_metric_boxplot(
                    full_df,
                    metric,
                    weekdays,
                    title=f"{DISPLAY_NAMES[metric]} | All"
                )
                st.pyplot(fig_all, use_container_width=True)
                plt.close(fig_all)

                stats_all = build_stats_table(
                    full_df, metric, weekdays,
                    group_type="all", group_name="all"
                )
                st.dataframe(stats_all, use_container_width=True)

            for tab_obj, pos in zip(inner_tabs[1:], inner_tab_names[1:]):
                with tab_obj:
                    sub = full_df[full_df["position"] == pos].copy()
                    if len(sub) == 0:
                        st.info("このポジションのデータはありません。")
                        continue

                    fig_pos = plot_metric_boxplot(
                        sub,
                        metric,
                        weekdays,
                        title=f"{DISPLAY_NAMES[metric]} | {pos}"
                    )
                    st.pyplot(fig_pos, use_container_width=True)
                    plt.close(fig_pos)

                    stats_pos = build_stats_table(
                        sub, metric, weekdays,
                        group_type="position", group_name=pos
                    )
                    st.dataframe(stats_pos, use_container_width=True)