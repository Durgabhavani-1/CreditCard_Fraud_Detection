import unittest
from streamlit.testing.v1 import AppTest

class DashboardTest(unittest.TestCase):
    def test_dashboard_workflow(self):
        app=AppTest.from_file("app.py",default_timeout=60).run()
        self.assertFalse(app.exception)
        next(r for r in app.radio if r.label=="Model source").set_value("Synthetic demo").run()
        next(r for r in app.radio if r.label=="Navigation").set_value("Single transaction").run()
        self.assertFalse(app.exception)
        app.selectbox[0].set_value("Synthetic example A").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="Fraud score" for m in app.metric))
        next(r for r in app.radio if r.label=="Navigation").set_value("Batch screening").run()
        next(r for r in app.radio if r.label=="Data source").set_value("Synthetic example batch").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="Screened" for m in app.metric))
        next(r for r in app.radio if r.label=="Navigation").set_value("Model evaluation").run()
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label=="ROC AUC" for m in app.metric))
        next(r for r in app.radio if r.label=="Navigation").set_value("About").run()
        self.assertFalse(app.exception)
