"""Small behavioral checks for pseudo-label gates and label-restricted interfaces."""
import inspect
import json
import numpy as np
from reliable import evidence, pseudo_set, reliability, RULE


def main():
    classes = 65
    teacher = np.full((150,classes), .05/(classes-1))
    teacher[:,0] = .95
    student = teacher.copy()
    student[100:,0],student[100:,1] = student[100:,1].copy(),student[100:,0].copy()
    rel = np.full(classes,.9)
    quality,eligible,scores = evidence(student,teacher,rel)
    assert eligible[:100].all() and not eligible[100:].any()
    assert (scores[100:] > scores[:100].max()).all()
    assert (quality[100:]==0).all()
    ids = np.arange(150)
    selected = pseudo_set(ids,student,teacher,rel)
    assert len(selected['ids'])==RULE['pseudo_per_class']
    assert np.array_equal(selected['ids'],np.arange(RULE['pseudo_per_class']))
    assert np.allclose(selected['targets'].sum(1),1)
    assert not len(pseudo_set(ids,student,teacher,np.zeros(classes))['ids'])
    # A wrong queried teacher prediction must reduce reliability for that predicted class.
    val = np.arange(10)
    before = reliability(teacher,val,np.zeros(10,dtype=int),np.array([],dtype=int),np.array([],dtype=int))
    after = reliability(teacher,val,np.zeros(10,dtype=int),np.array([100]),np.array([1]))
    assert after[0] < before[0] and np.array_equal(after[1:],before[1:])
    assert 'labels' not in inspect.signature(pseudo_set).parameters
    assert 'oracle' not in inspect.signature(reliability).parameters
    print(json.dumps(dict(passed=True,checks=['agreement_gate','confidence_weight','class_cap','deterministic_ties',
                                           'unreliable_class_rejection','queried_teacher_error_update','restricted_label_interfaces'])))


if __name__=='__main__':
    main()
