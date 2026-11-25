"""Target-specific gap metadata models reused from chronological fusion experiment.

The reconstructed configurations are frozen for this exploratory comparison.
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.pipeline import Pipeline
from metadata_plot_fusion_reference_v01 import ALL_63,make_preproc,prep_matrix
TARGETS=['critic_score','audience_score','signed_gap','absolute_gap']
MODELS=['dummy_median','metadata','review','equal_blend','convex','ridge_stack','selected']

def gap_metadata_predict(train,ev,target,args):
    if target=='signed_gap':
        fs=[f for f in ALL_63 if f not in ('us_theatrical_release_day_of_year_sin',
               'us_theatrical_release_day_of_year_cos') and train[f].notna().any()]
        xtr,xev=prep_matrix(train,ev,fs)
        model=Pipeline([('preprocess',make_preproc(fs)),
            ('estimator',HistGradientBoostingRegressor(loss='absolute_error',
                learning_rate=.05,max_iter=args.hgb_iter,max_leaf_nodes=63,
                min_samples_leaf=args.hgb_min_leaf,l2_regularization=1,
                early_stopping=False,random_state=163))])
        model.fit(xtr,train[target].to_numpy(float))
        return model.predict(xev),{'algorithm':'HGBT_signed_gap_reconstructed',
                'feature_count':len(fs),'not_frozen_numerical_parity':True}
    if target=='absolute_gap':
        fs=[f for f in ALL_63 if train[f].notna().any()]
        xtr,xev=prep_matrix(train,ev,fs)
        pred=[]
        for seed in args.rf_seeds:
            model=Pipeline([('preprocess',make_preproc(fs)),
                ('estimator',RandomForestRegressor(n_estimators=args.rf_trees,
                    max_depth=None,min_samples_leaf=5,max_features=11,
                    random_state=seed,n_jobs=args.jobs,bootstrap=True))])
            model.fit(xtr,train[target].to_numpy(float))
            pred.append(model.predict(xev))
        return np.mean(pred,axis=0),{'algorithm':'RF_absolute_gap_EXPLORATORY',
                'feature_count':len(fs),'max_features':11,'trees_per_seed':args.rf_trees,
                'seed_count':len(args.rf_seeds),'not_frozen_numerical_parity':True}
    raise ValueError('Unknown gap target: '+target)
