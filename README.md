# Career Aspiration Prediction

Given a student's grades and study habits, suggest 3 careers out of 17.

**Corrected in December 2026.** My first version of this project reported a Hit Rate@3 of 0.858. That number came from a data leak. With the leak fixed, the best model scores about 0.68.

## The leak

The training file has 4,800 rows, and the problem page calls `id` a unique student ID. But rows whose ids are 2,000 apart are the same student:

| id | gender | absences | study hours | math | career |
|---|---|---|---|---|---|
| 2 | female | 2 | 47 | 80 | Doctor |
| 2002 | female | 2 | 47 | 77 | Doctor |
| 4002 | female | 2 | 47 | 99 | Doctor |

The 4,800 rows are really 1,987 students. I had split the rows at random, so copies of one student landed in both training and validation. The model had already seen the student and memorized them.

I missed it at first because the scores change between copies, so pandas finds no duplicate rows. A later review of the notebook turned it up.

## What changed

Same Random Forest, with the only difference being where the copies go:

| Features | Copies split up | Copies kept together |
|---|---|---|
| All 12 | 0.764 | **0.680** |
| 5, no subject scores | 0.857 | **0.549** |

![The same forest scored two ways](images/validation_fix.png)

I first reported that dropping all 7 subject scores made the model better. It makes it worse. Without the scores, the copies look almost identical, so the model had an easier time recognising them.

## Results

Hit Rate@3 counts a hit when the real career is one of the 3 suggestions. Each score is the average of 15 folds, with every student kept in one fold.

| Model | Hit Rate@3 |
|---|---|
| Random guessing | 0.176 |
| Always the 3 most common careers | 0.424 |
| Decision Tree | 0.563 |
| Logistic Regression | 0.673 |
| Random Forest | 0.680 |

- The forest and logistic regression are too close to call.
- Weekly study hours are the strongest feature, well ahead of all 7 scores added up.
- Balancing the classes costs 0.028, because Hit Rate@3 counts every row the same.

My two hAIplay submissions scored 0.782 with 12 features and 0.893 with 5. The test set has the same problem: 96.8% of its rows have a copy in the training file. I would not expect those scores on new students.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `career_aspiration_prediction.ipynb` and run all cells. It takes a few minutes. The data is already in `data/`.

## Notes

This was my first machine learning project, built in summer 2026 during an introductory AI/ML course on the hAIplay platform (hAIppy). The dataset came from the course.

[MIT License](LICENSE)
