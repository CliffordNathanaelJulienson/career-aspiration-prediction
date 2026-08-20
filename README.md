# Career Aspiration Prediction

Recommending a shortlist of 3 careers to a student from their grades and study habits, using a Random Forest. The interesting result is that the grades barely mattered.

## Results

Everything in this table is measured on training data I held out, so you can reproduce all of it by running the notebook.

| Model | Features | How it was measured | Hit Rate@3 |
|---|---|---|---|
| Random guessing | | 3 picks out of 17 classes | 0.176 |
| Decision Tree (depth 10) | 12 | single 960 student holdout | 0.633 |
| Logistic Regression | 12 | single 960 student holdout | 0.699 |
| Random Forest (200 trees) | 12 | single 960 student holdout | 0.779 |
| Random Forest (300 trees) | 12 | repeated 5 fold CV, 15 runs | 0.763 |
| **Random Forest (300 trees)** | **5 behavioural only** | **repeated 5 fold CV, 15 runs** | **0.858** |

Two submissions were scored on the hAIplay leaderboard. The test labels are not public, so these are the platform's numbers and the notebook cannot recompute them:

| Submission | Leaderboard Hit Rate@3 |
|---|---|
| Random Forest, all 12 features | 0.782 |
| Random Forest, 5 behavioural features | **0.893** |

Top-1 accuracy of the same 12 feature Random Forest is only **0.476**. That gap between 0.476 and 0.779 is the whole point of the problem, and I explain why below.

## The problem

Picking a career is one of the bigger decisions a student makes, and most high school and early university students make it without much idea of where their own strengths point. The question here is whether a model can look at a student's academic record and study habits and suggest careers that actually fit.

There are 17 possible careers: Software Engineer, Business Owner, Social Network Studies, Banker, Lawyer, Accountant, Doctor, Real Estate Developer, Stock Investor, Construction Engineer, Artist, Game Developer, Government Officer, Teacher, Designer, Scientist and Writer.

The metric is Hit Rate@3. The model gives 3 recommendations per student and gets credit if the student's real aspiration is any one of them.

That framing is the part worth understanding before reading the numbers. This is a recommendation problem, not a prediction problem. Plenty of students have flat, unremarkable academic profiles where four or five careers are all equally reasonable, and a model forced to commit to a single answer would look wrong even when its reasoning was fine. A shortlist is both fairer to score and closer to what you would actually want to put in front of a student.

## The data

4,800 students in the training set, 1,200 in the test set, 12 features each.

| Group | Columns |
|---|---|
| Subject scores (0 to 100) | math, history, physics, chemistry, biology, english, geography |
| Behavioural | weekly self study hours, absence days, part time job, extracurricular activities |
| Demographic | gender |

Both CSV files are small and live in `data/` in this repo, so the notebook runs with no setup beyond installing the requirements.

Two things about the data shaped the work:

**The classes are very unbalanced.** Software Engineer has 756 students, Writer has 77. Roughly a 10 to 1 gap between the most and least common career.

**2,678 values are missing, and every one of them is a subject score.** No behavioural column has any gaps. The missing scores are spread evenly across all 7 subjects, between 352 and 418 each, which looks like data dropped at random rather than something meaningful. I filled them with the training set mean and tested that assumption later by adding a "how many scores are missing" feature, which did not help. So the assumption held.

## Approach

**Filling and encoding.** Mean fill for the missing scores, booleans cast to 0 and 1, gender mapped to 0 and 1. Both the fill values and the scaler are computed on the training split only and then applied to validation and test. Computing them over the test set would leak information the model is not supposed to have and would make my own validation score look better than the model really is.

**Three models, simplest first.** Logistic Regression as a baseline to see how much of the problem is linearly separable, a single Decision Tree, then a Random Forest.

**Why Random Forest won.** Hit Rate@3 does not care what the model's single best guess is. It cares whether the ranking of all 17 classes puts the right one near the top, which means the quality of the predicted probabilities matters more than the top pick. A single decision tree gives poor probability estimates, because a leaf holding 9 students can only produce probabilities in ninths. Averaging 200 trees smooths that into something with enough resolution to rank 17 classes sensibly. That is the reason for the gap between 0.633 and 0.779.

**Tuning taught me to distrust one round of cross validation.** My first 5 fold sweep picked 500 trees as the winner. Repeating the whole thing 3 times with different shuffles, giving 15 scores instead of 5, showed that the top settings were separated by about 0.001 with a standard error of roughly 0.002 each. The gap was smaller than the uncertainty, so the first sweep had found noise, not a better model. I kept plain 300 trees, since between two settings I cannot tell apart I would rather have the one without the extra constraint.

**Class balancing made it worse**, consistently, by about 1.5 points. Balancing is the reflex move on an imbalanced dataset, but it optimises for treating all 17 classes equally, and Hit Rate@3 counts students. Most students want one of the common careers, so telling the model to care more about Writers just costs hits on everyone else. Matching the metric mattered more than the general hygiene instinct.

## Results in detail

### Some careers have an academic signature and some have none

![Subject strengths by career](images/subject_strengths.png)

Raw average scores are hard to read, because a career whose students are generally strong lights up everywhere and tells you nothing about direction. This chart shows each career's scores relative to its own overall average, so it answers what a group is comparatively good at rather than how good they are.

Writers sit 9.7 points above their own average in english, Software Engineers 9.0 above in math, Game Developers 8.4 above in physics. Accountants have the strongest mark of all and it is negative: 13.7 points below their own average in biology.

Now look at the rows that are almost entirely pale. Artist, Social Network Studies, Government Officer and Teacher have no academic direction the scores can see at all. Those students are the concrete reason a top-1 model was never going to work here.

### The model comparison

![Model comparison](images/model_comparison.png)

Every model beats random guessing by a wide margin. Asked for one answer the Random Forest is right less than half the time; allowed 3 it is right about three quarters of the time. The right career is very often sitting in second or third place, exactly as the pale rows above would predict.

### The result that changed the project

![Permutation importance](images/feature_importance.png)

This is a permutation importance check: shuffle one column so it becomes noise, measure how much accuracy drops, put it back, repeat. A feature that matters causes a big drop.

`weekly_self_study_hours` scores 0.297. All 7 subject scores put together score 0.137, less than half as much. The next best single feature, absence days, is 0.060.

I ran this last. I had spent the whole project engineering features out of the subject scores, because grades are the obvious thing in a dataset about students, and I had never once checked what the model was actually using.

So I tested the blunt version of the idea: throw away all 7 subject scores and keep only the 5 behavioural features. Cross validated Hit Rate@3 went from 0.763 to **0.858**, and the leaderboard score went from 0.782 to **0.893**. Removing more than half the features made the model substantially better.

## What did not work

Before I ran the importance check, I tried four feature engineering ideas. All four were tested against the same repeated cross validation baseline of 0.763, and all four made things worse.

| Idea | Hit Rate@3 | vs baseline |
|---|---|---|
| Baseline, mean fill | 0.763 | |
| Median fill instead of mean | 0.761 | -0.002 |
| Add a count of missing scores | 0.753 | -0.010 |
| Add average score across subjects | 0.747 | -0.016 |
| Add best subject and score spread | 0.749 | -0.014 |

The reason is the same in every case. A Random Forest can already build these itself. An average across 7 columns, the spread between highest and lowest, the effect of a filled in value: trees can approximate all of that by splitting. What my engineered columns actually did was add more candidate features for the forest to sample at each split, which dilutes the chance of picking a genuinely useful one. Handing a model a feature it can derive is not free.

The strength profile idea was the one I expected to work, because the heatmap above suggests careers differ by comparative strength rather than raw level. It still lost.

In hindsight all four were doomed for the same reason: they were elaborate ways of rearranging the part of the dataset the model was barely using.

## What I would take to the next project

- **Check what the model is using before trying to improve it.** One permutation importance call takes two minutes and would have saved every hour I spent on subject scores.
- **More features can make a model worse.** Not because the extra columns are wrong, but because every useless candidate dilutes split selection in a Random Forest.
- **Match validation to the metric, not to habit.** Class balancing hurt here, and a single round of 5 fold cross validation was not precise enough to rank close settings.
- **Behaviour beat ability.** The most useful thing to know about a student here is how many hours a week they choose to study on their own. That is not a measure of how capable they are, it is a measure of what they are willing to spend time on, and it predicts what they want to do with their life better than any exam result does.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Then open `career_aspiration_prediction.ipynb` and run all cells. The data is already in `data/`, nothing to download. The whole notebook runs in about 90 seconds on a laptop, and every random seed is fixed so the numbers come out the same each time.

Written against Python 3.13. Package versions are pinned in `requirements.txt`; a different scikit-learn version may move the last digit or two.

## Repo layout

```
career_aspiration_prediction.ipynb   the whole project, structured as a report
data/                                both CSVs, small enough to live here
images/                              charts exported by the notebook
outputs/                             generated submission files (gitignored)
```

## Notes

Built during an introductory AI/ML course in summer 2026, on the hAIplay platform (hAIppy). 
This was my first machine learning project. The dataset came from the course.

Licensed under the [MIT License](LICENSE).
