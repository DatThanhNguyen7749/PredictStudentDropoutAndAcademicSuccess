from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib, json
from pathlib import Path

RANDOM_STATE = 42

def train_models(df, output_dir='outputs', progress=None):
    X, y = df.drop(columns=['Target']), df['Target'].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, random_state=RANDOM_STATE, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    mlp = Pipeline([('scaler', StandardScaler()), ('mlp', MLPClassifier(random_state=42, max_iter=300, tol=1e-3, early_stopping=False))])
    mlp_grid = {'mlp__hidden_layer_sizes': [(50,), (100,)], 'mlp__activation': ['relu'], 'mlp__solver': ['adam'], 'mlp__alpha': [.0001], 'mlp__learning_rate_init': [.001]}
    tree = DecisionTreeClassifier(random_state=42)
    tree_grid = {'criterion': ['gini','entropy'], 'max_depth': [None,10,20], 'min_samples_split': [2,10], 'min_samples_leaf': [1,4]}
    searches = {}
    for name, estimator, grid in [('MLP', mlp, mlp_grid), ('Decision Tree', tree, tree_grid)]:
        if progress: progress(f'Đang GridSearchCV: {name}')
        search = GridSearchCV(estimator, grid, scoring='f1_macro', cv=cv, n_jobs=1, refit=True, return_train_score=True, error_score='raise')
        search.fit(X_train, y_train)
        searches[name] = search
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, search in searches.items():
        model = search.best_estimator_
        pred = model.predict(X_test)
        metrics = {'Accuracy': accuracy_score(y_test,pred), 'Macro Precision': precision_score(y_test,pred,average='macro',zero_division=0), 'Macro Recall': recall_score(y_test,pred,average='macro',zero_division=0), 'Macro F1-score': f1_score(y_test,pred,average='macro',zero_division=0), 'Weighted F1-score': f1_score(y_test,pred,average='weighted',zero_division=0)}
        safe = name.lower().replace(' ','_')
        joblib.dump(model, out/f'best_{safe}_model.joblib')
        artifacts[name] = {'model':model, 'search':search, 'predictions':pred, 'metrics':metrics, 'report':classification_report(y_test,pred,output_dict=True,zero_division=0), 'confusion_matrix':confusion_matrix(y_test,pred,labels=['Dropout','Enrolled','Graduate'])}
    metadata = {'random_state':42,'test_size':.2,'cv_folds':5,'scoring':'f1_macro','classes':['Dropout','Enrolled','Graduate'],'features':list(X.columns),'best_params':{k:v['search'].best_params_ for k,v in artifacts.items()},'cv_macro_f1':{k:float(v['search'].best_score_) for k,v in artifacts.items()}}
    (out/'model_metadata.json').write_text(json.dumps(metadata,indent=2,default=str),encoding='utf-8')
    return {'X_train':X_train,'X_test':X_test,'y_train':y_train,'y_test':y_test,'artifacts':artifacts,'metadata':metadata}
