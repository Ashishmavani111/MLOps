step 1:- pip install panda & pip install numpy
step 2:- import pandas and numpy library

series (use to work on single column) and dataframe (used to work on multiple rows and columns)
series ex.:- pd.Series([10, 20, 30, 40])
dataframe ex. :- (dictionary) data = {
					'Name' : ['Amit', 'Neha', 'Ravi', 'Payal'],
					'Age' : [23, 25, 22, 24],
					'Salary' : [30000, 35000, 28000, 40000] 	
			      }
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Day 2 | 24/02/2026 | Tuesday

MLOps Lifecycle
Data Preperation
Model Training
Model Evaluation
Deployment
Monitoring and Maintenance 


project
	/data 			//datasets
	/src 			//ML code
	/models 		//Saved models
	/notebooks 		//Experiments
	requirements.txt
	README.md

Experiment tracking
Experiment tracking is the process of systematically recording and comparing machine learning experiments to ensure reproducibility and optimal model selection.

ex:-
Experiment tracking is like a lab notebook for ML experiments.
Every change is recorded, dated, and compared.


What is MLflow?
MLflow is a open-source tool used to manage the ML lifecycle, especially experiment tracking.
MLflow answers:
Which model performed best?
What parameters were used?
Can we reproduce the result?

MLflow tracks 3 main things:
1. Parameters
-max_iter = 200

2. Metrics
-Accuracy
-Precision
-Loss

3. Models (Artifacts)
-Training model files
-Saved for deployment



Pickle file
joblib file


what is Version Control?
Version Control is a system that helps us:
-Track changes in code
-Save different versions of files
-Go back to older version if something 





Without Git
-Confusion
-No history
-Easy to use working code

With Git
-Single project folder
-Git keeps track of
 -What changed
 -When
 -Why

Importance of Git
Team Collaboration
Roll Back Changes
Professional Flow

Git

Basic Git Command
git init
git status
git add
git commit
git branch
git push