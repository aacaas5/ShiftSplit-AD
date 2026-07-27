from evaluation.bootstrap import bootstrap_auroc_ci


def test_bootstrap_ci():
    result=bootstrap_auroc_ci([0,0,1,1],[0,.1,.9,1],100,seed=1)
    assert result["point_estimate"]==1 and result["valid_bootstrap_count"]>0
