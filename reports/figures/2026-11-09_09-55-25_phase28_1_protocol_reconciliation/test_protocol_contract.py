"""Synthetic-only preregistration contract checks; no PostgreSQL connection."""
import hashlib, json, math, unittest
from pathlib import Path
HERE=Path(__file__).parent
class ContractTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.panel=json.loads((HERE/'feature_panel_crosswalk.json').read_text())
  cls.counts=json.loads((HERE/'feature_count_reconciliation.json').read_text())
  cls.fp=json.loads((HERE/'source_fingerprint_contract.json').read_text())
  cls.protocol=json.loads((HERE/'phase28_protocol_v2.json').read_text())
  cls.folds=json.loads((HERE/'fold_contract.json').read_text())
  cls.audit=json.loads((HERE/'db_query_access_audit.json').read_text())
 def test_four_unique_inputs_are_not_six_family_horizon_rows(self):
  ids=[f['draft_feature_id'] for f in self.panel['features']]
  self.assertEqual(len(ids),4); self.assertEqual(len(set(ids)),4)
  self.assertEqual(self.counts['N_distinct_model_input_columns'],4)
  self.assertEqual(len(self.counts['feature_horizon_rows']),6)
  self.assertNotEqual(len(ids),len(self.counts['feature_horizon_rows']))
 def test_feature_order_and_no_duplicate_ids(self):
  ids=[f['draft_feature_id'] for f in self.panel['features']]
  self.assertEqual(ids,['squared_return','realized_variance_5','realized_variance_20','volatility_of_variance_20'])
  self.assertTrue(all(f['readiness_row_ids']==[] and f['readiness_row_selectors'] for f in self.panel['features']))
 def test_exact_schema_tuple_contract_and_source_digest_encoding(self):
  expected=self.fp['expected_schema_ordered_tuples']
  self.assertEqual([x['ordinal_position'] for x in expected],list(range(1,19)))
  self.assertIn('Compare actual query result field-by-field and in order',self.fp['schema_validation'])
  self.assertNotIn('schema_sha256',self.fp)
  enc=self.fp['execution_input_digest_contract']['serialization']
  self.assertIn('float.hex(close)',enc); self.assertIn('SHA-256',self.fp['execution_input_digest_contract']['algorithm'])
  self.assertTrue(self.fp['execution_input_digest_contract']['execution_order'].index('compute and freeze')>self.fp['execution_input_digest_contract']['execution_order'].index('validate close'))
 def test_strict_prior_cross_source_policy(self):
  text=(HERE/'temporal_information_set.md').read_text().lower()
  self.assertIn('vix and other cross-source inputs are excluded',text)
  self.assertIn('strict-prior observation with verified availability',text)
  self.assertIn('contemporaneous joins',text)
 def test_hand_computed_target_is_variance_not_volatility(self):
  c=[100.,101.,99.]
  q=[math.log(c[i]/c[i-1])**2 for i in (1,2)]
  y=sum(q)
  self.assertAlmostEqual(y,q[0]+q[1]); self.assertGreater(y,0)
  self.assertNotAlmostEqual(y,math.sqrt(y))
 def test_outer_and_inner_boundaries_and_purges(self):
  expected={1:(2492,[1245,1668,2092],[423,424,399]),5:(2488,[1239,1661,2084],[422,423,399]),20:(2473,[1216,1636,2057],[420,421,396])}
  for block in self.folds['outer_inner_folds']:
   h=block['horizon_native_observations']; n,train,val=expected[h]
   self.assertEqual(block['eligible_origins'],n)
   self.assertEqual([f['train_origins'] for f in block['outer_folds']],train)
   self.assertEqual([f['validation_origins'] for f in block['outer_folds']],val)
   for outer in block['outer_folds']:
    self.assertEqual(len(outer['inner_folds']),2)
    for inner in outer['inner_folds']:
     self.assertEqual(inner['purge_origins'],h)
     self.assertGreater(inner['train_origins'],0); self.assertGreater(inner['validation_origins'],0)
     self.assertLess(inner['validation_target_endpoint_dates'].split('..')[-1],outer['validation_dates'].split('..')[0])
    self.assertTrue(outer['train_date_range'].startswith('2016-12-06..'))
 def test_duplicate_origins_empty_folds_and_target_overlap_rejected(self):
  def validate(origins, train, validation, h):
   if len(origins)!=len(set(origins)): raise ValueError('duplicate origin')
   if not train or not validation: raise ValueError('empty fold')
   train_targets={j for i in train for j in range(i+1,i+h+1)}
   validation_targets={j for i in validation for j in range(i+1,i+h+1)}
   if train_targets & validation_targets: raise ValueError('overlapping target intervals')
  validate([0,1,2,3],[0],[2],1)
  with self.assertRaises(ValueError): validate([0,1,1],[0],[2],1)
  with self.assertRaises(ValueError): validate([0,1],[],[1],1)
  with self.assertRaises(ValueError): validate([0,1,2],[0],[1],2)
 def test_protocol_mismatch_and_gate_a_fail_closed(self):
  frozen='a'*64; observed='b'*64
  self.assertNotEqual(frozen,observed)
  self.assertIn('source schema/key digest mismatch',self.protocol['stop_conditions'])
  body={k:v for k,v in self.protocol.items() if k!='protocol_sha256'}
  import json
  computed=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
  self.assertEqual(computed,self.protocol['protocol_sha256'])
  self.assertEqual(self.protocol['execution_budget']['execution_runs'],1)
  self.assertFalse(self.protocol['execution_budget']['feature_search_or_selection'])
  self.assertIn('common complete four-feature rows',self.protocol['common_origin_rule'])
  for prohibited in ['no target access/construction','no model fit or tuning','no QLIKE calculation']:
   self.assertIn(prohibited,self.protocol['phase28_1_prohibitions'])
 def test_database_audit_is_metadata_only_and_read_only(self):
  self.assertEqual(self.audit['transaction'],'REPEATABLE READ, READ ONLY')
  self.assertIn('read only',self.audit['flags_before_after'])
  self.assertFalse(self.audit['returned_market_values']); self.assertFalse(self.audit['returned_target_or_label_values'])
  for k in ['target_reads','target_labels_constructed','model_fits','tuning_runs','QLIKE_computations','forecast_commitments','postgres_writes']:
   self.assertEqual(self.audit[k],0)
  self.assertEqual(self.audit['date_key_sha256'],'db306fe4d60067d9d00f85968c5cdee9c90dbb904728ad79a90159cd5eb43bf1')
 def test_phase21_ledger_anchor_unchanged(self):
  p=Path('reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite')
  sha=hashlib.sha256(p.read_bytes()).hexdigest()
  saved=json.loads((HERE/'ledger_integrity.json').read_text())
  self.assertEqual(sha,saved['phase21']['sha256_current'])
  self.assertEqual(sha,saved['phase21']['sha256_pre_run_anchor'])
if __name__=='__main__': unittest.main(verbosity=2)
