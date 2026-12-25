import io
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fraudshield.demo import make_demo, demo_examples
from fraudshield.schema import FEATURES, prepare_training, read_csv, validate_features
from fraudshield.training import train, split_data, candidates
from fraudshield.predict import predict, load_bundle

class FraudShieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_demo(850)
        cls.bundle = train(cls.data)

    def test_identifier_and_target_excluded(self):
        x,y,_ = prepare_training(self.data.assign(id=range(len(self.data))))
        self.assertEqual(list(x),FEATURES)
        self.assertEqual(len(y),len(x))

    def test_split_and_scaler_fit_only_train(self):
        x,y,_ = prepare_training(self.data)
        a,b,c,ya,yb,yc = split_data(x,y)
        self.assertFalse(set(a.index)&set(b.index))
        self.assertFalse(set(a.index)&set(c.index))
        self.assertFalse(set(b.index)&set(c.index))
        p = candidates()["Logistic Regression"].fit(a,ya)
        np.testing.assert_allclose(p.named_steps["scale"].mean_,a.mean())
        self.assertEqual(int(p.named_steps["scale"].n_samples_seen_),len(a))

    def test_duplicates_removed(self):
        x,y,q=prepare_training(pd.concat([self.data,self.data.iloc[:1]]))
        self.assertEqual(q["duplicate_rows_removed"],1)

    def test_conflicting_duplicate_rejected(self):
        conflicting=self.data.iloc[:1].copy()
        conflicting["Class"]=1-conflicting["Class"]
        with self.assertRaisesRegex(ValueError,"conflicting"):
            prepare_training(pd.concat([self.data,conflicting]))

    def test_missing_and_invalid_features(self):
        sample=demo_examples()
        for invalid in [sample.drop(columns="V1"),sample.assign(V1=np.inf),sample.assign(Amount=-1)]:
            with self.assertRaises(ValueError):
                validate_features(invalid)

    def test_bad_label(self):
        with self.assertRaises(ValueError):
            prepare_training(self.data.assign(Class=3))

    def test_duplicate_csv_header(self):
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            read_csv(io.BytesIO(b"V1,V1\n1,2"))

    def test_batch_inference_preserves_order_and_single_matches(self):
        sample=demo_examples()
        batch=predict(self.bundle,sample)
        self.assertEqual(len(batch),len(sample))
        self.assertTrue(batch.fraud_score.between(0,1).all())
        self.assertEqual(batch.row_number.tolist(),list(range(1,len(sample)+1)))
        one=predict(self.bundle,sample.iloc[[0]])
        self.assertAlmostEqual(one.fraud_score.iloc[0],batch.fraud_score.iloc[0])
        self.assertTrue((batch.prediction==(batch.fraud_score>=batch.threshold).astype(int)).all())

    def test_column_order_and_extra_data(self):
        x=demo_examples()
        a=predict(self.bundle,x)
        b=predict(self.bundle,x[x.columns[::-1]].assign(id="=unsafe",Class=1))
        pd.testing.assert_frame_equal(a,b)
        self.assertNotIn("id",b)

    def test_threshold_override(self):
        x=demo_examples()
        self.assertTrue((predict(self.bundle,x,0).prediction==1).all())
        with self.assertRaises(ValueError):
            predict(self.bundle,x,-.1)

    def test_batch_limit(self):
        with self.assertRaisesRegex(ValueError,"Maximum"):
            predict(self.bundle,pd.concat([demo_examples().iloc[:1]]*10001))

    def test_artifact_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.joblib"
            joblib.dump(self.bundle,path)
            clone=load_bundle(path)
            pd.testing.assert_frame_equal(predict(clone,demo_examples()),predict(self.bundle,demo_examples()))

    def test_metrics_and_selection(self):
        r=self.bundle["report"]
        self.assertEqual(r["source"],"synthetic_demo")
        self.assertEqual(r["model"],max(r["validation"],key=lambda k:r["validation"][k]["average_precision"]))
        self.assertEqual(sum(map(sum,r["test"]["confusion_matrix"])),r["splits"]["test"]["rows"])

if __name__=="__main__":
    unittest.main()
