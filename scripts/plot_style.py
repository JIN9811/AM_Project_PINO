"""Shared labels and colors for every current report, notebook and live figure."""
MODEL_COLORS = {
    'low':'#94a3b8', 'high':'#3377bb', 'lift':'#5d8791', 'proposed':'#7b8794',
    'high_local':'#239b80', 'global_local':'#e09135', 'conditioned':'#9b59b6',
    'ritz':'#c45159', 'ritz_only':'#8c735b',
}
MODEL_LABELS = {
    'low':'Basic model (6 modes)', 'high':'Shared base model',
    'lift':'Fixed interface correction', 'proposed':'Previous interface model',
    'high_local':'A: Interface correction',
    'global_local':'B: Added whole-field correction',
    'conditioned':'C: Geometry/material-aware',
    'ritz':'D: Variational correction', 'ritz_only':'Variational solver alone',
}
MODEL_LABELS_KO = {
    'low':'기본형 (Low)', 'high':'공통 기본모델 (High)',
    'lift':'고정 계면 보정 (Lift)', 'proposed':'기존 계면 보정',
    'high_local':'A · 계면 보정', 'global_local':'B · 전체 영역 보정 추가',
    'conditioned':'C · 형상·물성 맞춤 보정',
    'ritz':'D · 변분 보정', 'ritz_only':'신경망 없는 변분해',
}
FIELD_CMAP = 'turbo'
DIFFERENCE_CMAP = 'RdBu_r'
GROUP_LABELS = {
    'legacy_ID':'Earlier cases: within training range',
    'legacy_OOD15':'Earlier cases: material ratios 15',
    'new_ID':'New cases: within training range',
    'new_OOD15':'New cases: material ratios 15',
    'extension':'Changed position, size and material',
}
GROUP_LABELS_KO = {
    'legacy_ID':'기존 시험 · 학습 범위 안',
    'legacy_OOD15':'기존 시험 · 범위 밖 물성 (15배)',
    'new_ID':'새 시험 · 학습 범위 안',
    'new_OOD15':'새 시험 · 범위 밖 물성 (15배)',
    'extension':'위치·크기·물성 변경',
}


def apply_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white',
        'axes.labelcolor':'#172b3a','xtick.color':'#172b3a','ytick.color':'#172b3a',
        'savefig.dpi':170})
