# -*- coding: utf-8 -*-
"""
Feature configuration for the Multimodal Lung Cancer Risk-Stratification System (M4 XGBoost).
Defines the 123 locked input features (Age, Sex_male, 28 tongue, 83 face, 10 radial pulse)
in exact training order, feature groupings, and training-derived dual risk thresholds.
"""

TARGET_COLUMN = 'target'

# Training-derived out-of-fold Platt-calibrated dual thresholds (95% sensitivity / 95% specificity)
RISK_THRESHOLDS = {'low': 0.217, 'high': 0.725}

# Frozen out-of-fold logistic (Platt) recalibration equation (Table 3)
PLATT_PARAMS = {
    'intercept': -0.38359071133890216,
    'slope': 0.7082933639452184,
}

RANDOM_SEED = 42

# 123 locked M4 features in exact training order
FEATURE_NAMES = [
    'Age', 'Sex_male', 'TB-MEAN', 'Per-all', 'TB-Cr', 'TB-R',
    'TC-Cr', 'TB-I', 'TC-L', 'TC-Y', 'TB-b', 'TC-R',
    'TB-CON', 'TB-B', 'TC-CON', 'TC-Cb', 'TC-a', 'TB-G',
    'TB-Y', 'TC-H', 'TC-G', 'TB-H', 'TB-a', 'Per-part',
    'TB-S', 'TC-ENT', 'TC-S', 'TC-ASM', 'TB-ASM', 'TC-MEAN',
    'lipcolor-R', 'GLCM-idm_2', 'GLCM-idm_3', 'GLCM-asm_3', 'GLCM-con_2', 'GLCM-con_1',
    'GLCM-con_0', 'wholecolor-H', 'color-Cb-7', 'wholecolor-b', 'color-a-0', 'wholecolor-Cb',
    'color-Cb-1', 'color-Cr-6', 'lipcolor-Cb', 'color-b-4', 'wholecolor-S', 'color-H-6',
    'color-a-3', 'color-R-2', 'color-Cb-3', 'color-L-4', 'color-S-6', 'color-L-0',
    'color-R-6', 'color-b-6', 'color-B-1', 'color-R-1', 'lipcolor-Y', 'color-B-2',
    'color-Cb-2', 'lipcolor-S', 'color-R-0', 'color-Cb-0', 'color-S-2', 'color-G-1',
    'color-a-1', 'color-Cr-1', 'color-V-1', 'color-Cb-5', 'color-G-0', 'wholecolor-R',
    'color-V-6', 'wholecolor-V', 'color-Y-6', 'lipcolor-V', 'color-V-7', 'color-V-4',
    'color-S-3', 'color-G-5', 'wholecolor-Y', 'lipcolor-a', 'color-R-3', 'color-R-7',
    'color-Cr-4', 'color-b-3', 'color-G-2', 'color-G-3', 'color-Cr-5', 'color-R-4',
    'color-V-5', 'color-V-3', 'color-S-4', 'lipcolor-L', 'color-H-2', 'color-S-5',
    'color-b-5', 'color-L-7', 'wholecolor-B', 'color-Cr-7', 'color-L-2', 'wholecolor-L',
    'color-H-5', 'color-H-1', 'color-Cr-0', 'wholecolor-a', 'wholecolor-Cr', 'lipcolor-H',
    'GLCM-ent_2', 'GLCM-asm_0', 'GLCM-idm_0', 'GLCM-con_3', 'GLCM-idm_1', 'h4/h1',
    'h4', 'h5', 'h1/t1', 'h3/h1', 't4', 'w2/t',
    't1/t', 't5', 'w1/t',
]

N_FEATURES = len(FEATURE_NAMES)  # 123

# Feature groupings for display and Tree SHAP attribution summaries
FEATURE_GROUPS = {
    'demographics': ['Age', 'Sex_male'],
    'tongue_body': [f for f in FEATURE_NAMES if f.startswith('TB-')],
    'tongue_coating': [f for f in FEATURE_NAMES if f.startswith(('TC-', 'Per-'))],
    'pulse': [f for f in FEATURE_NAMES if any(f.startswith(p) for p in ('h', 't', 'w')) and not f.startswith('wholecolor-')],
    'lip_color': [f for f in FEATURE_NAMES if f.startswith('lipcolor-')],
    'glcm_texture': [f for f in FEATURE_NAMES if f.startswith('GLCM-')],
    'face_color': [f for f in FEATURE_NAMES if f.startswith(('color-', 'wholecolor-'))],
}

GROUP_DISPLAY_NAMES = {
    'demographics': 'Demographics',
    'tongue_body': 'Tongue Body',
    'tongue_coating': 'Tongue Coating',
    'pulse': 'Radial Pulse',
    'lip_color': 'Lip Colour',
    'glcm_texture': 'Facial Texture (GLCM)',
    'face_color': 'Facial Complexion',
}

FACE_COLOR_SUBGROUPS = {
    'whole': [f for f in FEATURE_GROUPS['face_color'] if f.startswith('wholecolor-')],
    'region': [f for f in FEATURE_GROUPS['face_color'] if f.startswith('color-')],
}

# Structured manual-entry dimensions (Demographics + Tongue + Face + Radial Pulse)
FEATURE_DIMENSIONS = [
    {
        'key': 'demographics',
        'display': 'Demographics',
        'display_cn': '人口学',
        'subgroups': [
            {
                'key': 'demographics_core',
                'display': 'Age & Sex (Sex_male: 0=Female, 1=Male)',
                'display_cn': '年龄与性别',
                'features': ['Age', 'Sex_male'],
            },
        ],
    },
    {
        'key': 'tongue',
        'display': 'Tongue',
        'display_cn': '舌象',
        'subgroups': [
            {
                'key': 'tongue_body',
                'display': 'Tongue Body',
                'display_cn': '舌质',
                'features': ['TB-Y', 'TB-Cr', 'TB-a', 'TB-b', 'TB-H', 'TB-I',
                             'TB-S', 'TB-MEAN', 'TB-CON', 'TB-ASM'],
            },
            {
                'key': 'tongue_coating',
                'display': 'Tongue Coating',
                'display_cn': '舌苔',
                'features': ['TC-Y', 'TC-Cb', 'TC-Cr', 'TC-L', 'TC-a', 'TC-H',
                             'TC-S', 'TC-MEAN', 'TC-CON', 'TC-ENT', 'TC-ASM'],
            },
            {
                'key': 'coating_index',
                'display': 'Coating Coverage',
                'display_cn': '舌苔覆盖指数',
                'features': ['Per-all', 'Per-part'],
            },
        ],
    },
    {
        'key': 'face',
        'display': 'Face',
        'display_cn': '面象',
        'subgroups': [
            {
                'key': 'lip_color',
                'display': 'Lip Colour',
                'display_cn': '唇色',
                'features': ['lipcolor-Y', 'lipcolor-Cb', 'lipcolor-L',
                             'lipcolor-a', 'lipcolor-H', 'lipcolor-S', 'lipcolor-V'],
            },
            {
                'key': 'face_whole',
                'display': 'Whole-Face Colour',
                'display_cn': '面色整体',
                'features': ['wholecolor-Y', 'wholecolor-Cb', 'wholecolor-Cr',
                             'wholecolor-L', 'wholecolor-a', 'wholecolor-b',
                             'wholecolor-H', 'wholecolor-S', 'wholecolor-V'],
            },
            {
                'key': 'face_region_0',
                'display': 'Face Region 0',
                'display_cn': '面色分区0',
                'features': ['color-Cb-0', 'color-Cr-0', 'color-L-0', 'color-a-0'],
            },
            {
                'key': 'face_region_1',
                'display': 'Face Region 1',
                'display_cn': '面色分区1',
                'features': ['color-Cb-1', 'color-Cr-1', 'color-a-1',
                             'color-H-1', 'color-V-1'],
            },
            {
                'key': 'face_region_2',
                'display': 'Face Region 2',
                'display_cn': '面色分区2',
                'features': ['color-Cb-2', 'color-L-2', 'color-H-2', 'color-S-2'],
            },
            {
                'key': 'face_region_3',
                'display': 'Face Region 3',
                'display_cn': '面色分区3',
                'features': ['color-Cb-3', 'color-a-3', 'color-b-3',
                             'color-S-3', 'color-V-3'],
            },
            {
                'key': 'face_region_4',
                'display': 'Face Region 4',
                'display_cn': '面色分区4',
                'features': ['color-Cr-4', 'color-L-4', 'color-b-4',
                             'color-S-4', 'color-V-4'],
            },
            {
                'key': 'face_region_5',
                'display': 'Face Region 5',
                'display_cn': '面色分区5',
                'features': ['color-Cb-5', 'color-Cr-5', 'color-b-5',
                             'color-H-5', 'color-S-5', 'color-V-5'],
            },
            {
                'key': 'face_region_6',
                'display': 'Face Region 6',
                'display_cn': '面色分区6',
                'features': ['color-Cr-6', 'color-b-6', 'color-H-6',
                             'color-S-6', 'color-V-6'],
            },
            {
                'key': 'face_region_7',
                'display': 'Face Region 7',
                'display_cn': '面色分区7',
                'features': ['color-Cb-7', 'color-Cr-7', 'color-L-7', 'color-V-7'],
            },
            {
                'key': 'glcm_texture',
                'display': 'Facial Texture (GLCM)',
                'display_cn': '面部纹理（GLCM）',
                'features': ['GLCM-con_0', 'GLCM-con_1', 'GLCM-con_2', 'GLCM-con_3',
                             'GLCM-ent_2', 'GLCM-asm_0', 'GLCM-asm_3',
                             'GLCM-idm_0', 'GLCM-idm_1', 'GLCM-idm_2', 'GLCM-idm_3'],
            },
        ],
    },
    {
        'key': 'pulse',
        'display': 'Radial Pulse',
        'display_cn': '脉象',
        'subgroups': [
            {
                'key': 'pulse_wave',
                'display': 'Radial Pulse Waveform',
                'display_cn': '桡动脉脉搏波',
                'features': ['h4', 'h5', 'h3/h1', 'h4/h1', 'h1/t1',
                             't4', 't5', 't1/t', 'w1/t', 'w2/t'],
            },
        ],
    },
]

DIMENSION_FEATURES = [f for dim in FEATURE_DIMENSIONS
                      for sg in dim['subgroups'] for f in sg['features']]

EXTRA_MODEL_FEATURES = [f for f in FEATURE_NAMES if f not in DIMENSION_FEATURES]
