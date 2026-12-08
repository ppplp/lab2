import tempfile
import unittest
from pathlib import Path
from pandas_tasks import analyze_titanic
from correlation_tasks import analyze_brain_correlations
from grader_contracts.pandas_tasks import TitanicInput
from grader_contracts.correlation_tasks import BrainDataInput

class Lab2Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.folder=Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()
    def test_titanic_aggregations_and_missing_values(self):
        p=self.folder/'titanic.csv'; p.write_text('Age,Pclass,Survived,Fare,Name\n20,3,0,7,A\n40,1,1,100,B\n,1,0,50,C\n31,2,1,20,D\n',encoding='utf-8')
        r=analyze_titanic(TitanicInput(str(p)))
        self.assertEqual(r.row_count,4); self.assertEqual(r.missing_by_column['Age'],1)
        self.assertEqual(r.adults_over_30_count,2); self.assertEqual(r.mean_age_by_pclass,{1:40.0,2:31.0,3:20.0})
        self.assertEqual(r.survival_rate_by_pclass,{1:0.5,2:1.0,3:0.0}); self.assertEqual(r.highest_fares,[100.0,50.0,20.0,7.0])
        self.assertTrue(all(type(k) is int for k in r.mean_age_by_pclass))
    def test_titanic_empty_age_group_and_short_fare_list(self):
        p=self.folder/'empty.csv'; p.write_text('Age,Pclass,Survived,Fare\n,1,0,5\n,1,1,2\n',encoding='utf-8')
        r=analyze_titanic(TitanicInput(str(p))); self.assertEqual(r.mean_age_by_pclass,{})
        self.assertEqual(r.highest_fares,[5.0,2.0])
    def test_age_boundary_is_strict(self):
        p=self.folder/'boundary.csv'; p.write_text('Age,Pclass,Survived,Fare\n30,1,1,10\n30.01,2,0,20\n',encoding='utf-8')
        self.assertEqual(analyze_titanic(TitanicInput(str(p))).adults_over_30_count,1)
    def test_brain_correlations_by_gender(self):
        p=self.folder/'brain.txt'; p.write_text('Gender\tFSIQ\tVIQ\tPIQ\tWeight\tHeight\tMRI_Count\nFemale\t1\t2\t3\t4\t5\t10\nFemale\t2\t4\t6\t5\t6\t20\nFemale\t3\t6\t9\t6\t7\t30\nMale\t1\t3\t2\tNA\t5\t30\nMale\t2\t2\t4\t70\t6\t20\nMale\t3\t1\t6\t80\t7\t10\n',encoding='utf-8')
        r=analyze_brain_correlations(BrainDataInput(str(p))); self.assertEqual((r.women_count,r.men_count),(3,3))
        self.assertAlmostEqual(r.women_mri_correlation['FSIQ'],1.0); self.assertAlmostEqual(r.men_mri_correlation['FSIQ'],-1.0)
        self.assertIn(r.strongest_mri_feature,{'FSIQ','VIQ','PIQ','Weight','Height'})
    def test_brain_na_values_are_supported(self):
        p=self.folder/'brain_na.txt'; p.write_text('Gender\tFSIQ\tVIQ\tPIQ\tWeight\tHeight\tMRI_Count\nFemale\t1\tNA\t3\t4\t5\t10\nFemale\t2\t4\t6\t5\t6\t20\nFemale\t3\t6\t9\t6\t7\t30\nMale\t1\t3\t2\t70\t5\t30\nMale\t2\t2\t4\t71\t6\t20\nMale\t3\t1\t6\t72\t7\t10\n',encoding='utf-8')
        r=analyze_brain_correlations(BrainDataInput(str(p))); self.assertTrue('VIQ' in r.women_mri_correlation)
    def test_invalid_columns_raise_error(self):
        p=self.folder/'wrong.csv'; p.write_text('A,B\n1,2\n',encoding='utf-8')
        with self.assertRaises(ValueError): analyze_titanic(TitanicInput(str(p)))

if __name__=='__main__': unittest.main()
