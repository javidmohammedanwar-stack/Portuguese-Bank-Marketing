import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from src.benchmark import (features, chronological_slices, make_models, choose_threshold,
                           budget_metrics, load_official, CATEGORICAL, NUMERIC, ROOT)
from src.fetch_data import extract

def examples():
    return pd.DataFrame({
        "default": ["no","unknown","no","yes"]*5,
        "housing": ["yes","no","unknown","no"]*5,
        "loan": ["no","no","yes","unknown"]*5,
        "poutcome": ["nonexistent","failure","success","nonexistent"]*5,
        "previous": [0,1,2,1]*5, "pdays": [999,999,4,6]*5,
        "duration": [1,2,300,500]*5, "y": ["no","no","yes","yes"]*5,
        "age": [22,34,45,67]*5, "campaign":[1,2,3,4]*5,
    })

class BenchmarkTests(unittest.TestCase):
    def test_feature_allowlist_and_sentinel(self):
        x=features(examples())
        self.assertEqual(list(x), CATEGORICAL+NUMERIC)
        self.assertTrue(pd.isna(x.iloc[0].recency_days))
        self.assertEqual(x.iloc[0].recency_known,0)
        self.assertEqual(x.iloc[2].recency_days,4)
        self.assertEqual(x.iloc[1]["default"],"unknown")

    def test_duration_and_target_cannot_change_features(self):
        df=examples(); x=features(df)
        df["duration"]=99999; df["y"]="yes"; df["campaign"]=100
        pd.testing.assert_frame_equal(x,features(df))

    def test_chronological_slices(self):
        blocks=chronological_slices(41188)
        ids=[set(range(41188)[b]) for b in blocks]
        self.assertEqual([len(i) for i in ids],[24712,8238,8238])
        self.assertEqual(len(set.union(*ids)),41188)
        self.assertFalse(ids[0]&ids[1] or ids[1]&ids[2] or ids[0]&ids[2])
        self.assertLess(max(ids[0]),min(ids[1]))
        self.assertLess(max(ids[1]),min(ids[2]))

    def test_all_models_fit_training_and_predict_unseen_category(self):
        df=examples(); x=features(df); y=df.y.eq("yes").astype(int)
        hold=x.iloc[:3].copy(); hold.loc[:, "housing"]="unseen"
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            for model in make_models().values():
                p=model.fit(x,y).predict_proba(hold)
                self.assertEqual(p.shape,(3,2))
                np.testing.assert_allclose(p.sum(axis=1),1)

    def test_threshold_and_budget(self):
        y=np.array([0,0,1,1]); p=np.array([.1,.2,.8,.9])
        self.assertGreater(choose_threshold(y,p),.2)
        self.assertEqual(budget_metrics(y,p,.5)["subscriptions"],2)
        self.assertEqual(budget_metrics(y,p,.5)["lift"],2)

    def test_bad_source_refused(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"fake.csv"; p.write_text("invalid data")
            with self.assertRaises(ValueError): load_official(p)
        with self.assertRaises(ValueError): extract(b"invalid zip")

    @unittest.skipUnless((ROOT/"data"/"bank-additional-full.csv").is_file(),"Official data not present")
    def test_verified_real_data(self):
        df,_=load_official(ROOT/"data"/"bank-additional-full.csv")
        self.assertEqual(len(df),41188)
        self.assertEqual(df.y.eq("yes").sum(),4640)

if __name__=="__main__":
    unittest.main()
