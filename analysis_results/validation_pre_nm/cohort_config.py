"""One config/sex-code gate for subsequent PRE-NM analyses."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

REPO=Path(__file__).resolve().parents[2]
CONFIG=Path(__file__).with_name('unified_config.yaml')


def read_config():
    return yaml.safe_load(CONFIG.read_text())


def apply_demographics(imaging,demographics,require_sex=True):
    assert not imaging.subject_id.duplicated().any()
    assert not demographics.subject_id.duplicated().any()
    joined=imaging.drop(columns=['SUBJECT_SEX','sex_code','sex_binary'],errors='ignore').merge(
        demographics[['subject_id','sex_code']],on='subject_id',how='left',validate='one_to_one')
    joined['sex_code']=pd.to_numeric(joined.sex_code,errors='coerce')
    joined.loc[~joined.sex_code.isin([1,2]),'sex_code']=np.nan
    joined['sex_binary']=joined.sex_code.map({1:0.,2:1.})
    if require_sex: joined=joined[joined.sex_binary.notna()].copy()
    return joined.reset_index(drop=True)


def load_cohort(require_sex=True):
    config=read_config()['cohort']
    imaging=pd.read_csv(REPO/config['imaging_manifest'])
    demo=pd.read_csv(REPO/config['demographics_table'])
    return apply_demographics(imaging,demo,require_sex)
