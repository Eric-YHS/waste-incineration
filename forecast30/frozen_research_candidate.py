"""Fixed research candidate for independent future-month replay, not release."""
from pathlib import Path
import json
import joblib
from robust_predictor import RobustPredictor
from research_transformer_gate import TransformerPredictor
from research_ensemble_gate import EnsembleGatePredictor

class FrozenResearchCandidate(EnsembleGatePredictor):
    def __init__(self,base):
        b=Path(base)
        self.tcns=[RobustPredictor(b/'round5',f'pressure_invariant_release_{s}') for s in [42,123]]
        self.tfs=[TransformerPredictor(b,'release',s) for s in [42,123]]
        rows=json.loads((b/'round17'/'results.json').read_text()); assert len(rows)==1 and rows[0]['fold']=='release'
        self.choice=rows[0]['selected']; self.gate=joblib.load(b/'round17'/'gate_release.joblib') if self.choice else None
        self.names=self.tcns[0].names
