import pandas as pd
from src.validation import validate_dataset, validate_model_structure
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

def test_model_structure():
    mlp=Pipeline([('scaler',StandardScaler()),('mlp',MLPClassifier())])
    tree=DecisionTreeClassifier()
    assert validate_model_structure(mlp,'MLP')
    assert validate_model_structure(tree,'Decision Tree')

def test_dataset_validator_detects_missing_target():
    df=pd.DataFrame({'feature':[1,2,3]})
    checks=validate_dataset(df)
    assert checks[0][1] is False
