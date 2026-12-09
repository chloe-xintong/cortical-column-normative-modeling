import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cohort_config import apply_demographics

class CohortTests(unittest.TestCase):
    def test_invalid_nine_is_missing_and_automatic_reentry(self):
        imaging=pd.DataFrame({'subject_id':['D0001','D0343'],'SUBJECT_SEX':[1,9]})
        demo=pd.DataFrame({'subject_id':['D0001','D0343'],'sex_code':[1,9]})
        result=apply_demographics(imaging,demo,True)
        self.assertEqual(result.subject_id.tolist(),['D0001'])
        allrows=apply_demographics(imaging,demo,False)
        self.assertTrue(pd.isna(allrows.loc[allrows.subject_id.eq('D0343'),'sex_binary'].iloc[0]))
        demo.loc[demo.subject_id.eq('D0343'),'sex_code']=2
        self.assertEqual(len(apply_demographics(imaging,demo,True)),2)

    def test_missing_demographics_never_imputed(self):
        imaging=pd.DataFrame({'subject_id':['D0001','D0343']})
        demo=pd.DataFrame({'subject_id':['D0001'],'sex_code':[2]})
        self.assertEqual(len(apply_demographics(imaging,demo,True)),1)

if __name__=='__main__':unittest.main()
