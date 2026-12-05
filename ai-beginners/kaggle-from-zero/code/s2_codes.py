CODES.update({
 "ex_setup": '# Set up code checking\nfrom learntools.core import binder\nbinder.bind(globals())\nfrom learntools.machine_learning.ex2 import *\nprint("Setup Complete")',
 "ex_step1": "import pandas as pd\n\n# Path of the file to read\niowa_file_path = '../input/home-data-for-ml-course/train.csv'\n\n# Fill in the line below to read the file into a variable home_data\nhome_data = pd.read_csv(iowa_file_path)\n\n# Call line below with no argument to check that you've loaded the data correctly\nstep_1.check()",
 "ex_describe": "# Print summary statistics in next line\nhome_data.describe()",
 "ex_step2_wrong": "# What is the average lot size (rounded to nearest integer)?\navg_lot_size = 10000\n\n# As of today, how old is the newest home (current year - the date in which it was built)\nnewest_home_age = 10\n\n# Checks your answers\nstep_2.check()",
 "ex_hint": "step_2.hint()\n#step_2.solution()",
 "ex_step2": "# What is the average lot size (rounded to nearest integer)?\navg_lot_size = 10517\n\n# As of today, how old is the newest home (current year - the date in which it was built)\nnewest_home_age = 2026 - 2010\n\n# Checks your answers\nstep_2.check()",
})
CODES.update({
 "ti_ls": "!ls -R /kaggle/input",
 "ti_read": 'import pandas as pd\n\ntrain_data = pd.read_csv("/kaggle/input/competitions/titanic/train.csv")\ntest_data = pd.read_csv("/kaggle/input/competitions/titanic/test.csv")\nprint(train_data.shape, test_data.shape)\ntrain_data.head()',
 "ti_val": 'from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.model_selection import train_test_split\n\nfeatures = ["Pclass", "Sex", "SibSp", "Parch"]\nX = pd.get_dummies(train_data[features])\ny = train_data["Survived"]\nX_test = pd.get_dummies(test_data[features])\n\n# hold back 20% of train.csv to check ourselves\nX_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=1)\nmodel = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)\nmodel.fit(X_tr, y_tr)\nprint(f"validation accuracy: {model.score(X_val, y_val):.4f}")',
 "ti_submit": 'model.fit(X, y)   # now train on all 891 passengers\npredictions = model.predict(X_test)\n\noutput = pd.DataFrame({"PassengerId": test_data.PassengerId, "Survived": predictions})\noutput.to_csv("submission.csv", index=False)\nprint(output.shape)\noutput.head()',
})
CODES.update({
 "bm_models": 'import kaggle_benchmarks as kbench\n\nprint(len(kbench.llms), "models available")\nprint("default:", kbench.llm.name)\nprint(*sorted(kbench.llms.keys()), sep="\\n")',
})
CODES.update({
 "bm_questions": '''import re
import pandas as pd

questions = pd.DataFrame([
    {"question": 'How many times does the letter "r" appear in the word "strawberry"?', "answer": "3"},
    {"question": 'How many times does the letter "s" appear in the word "Mississippi"?', "answer": "4"},
    {"question": "Which number is bigger: 9.11 or 9.9?", "answer": "9.9"},
    {"question": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost?", "answer": "5"},
    {"question": "Today is Wednesday. What day of the week will it be 10 days from now?", "answer": "saturday"},
    {"question": "How many minutes are there in 2.5 hours?", "answer": "150"},
    {"question": "How many days are there in February 2028?", "answer": "29"},
    {"question": "What is 17 × 24?", "answer": "408"},
    {"question": "How many centimeters are in 3.2 meters?", "answer": "320"},
    {"question": "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?", "answer": "1"},
])
questions''',
 "bm_task": '''RULE = "\\n\\nGive your final answer on the last line as: ANSWER: <answer>"

def final_answer(text):
    found = re.findall(r"ANSWER:\\s*(.+)", text)
    return found[-1].strip().strip(".*$ ").lower() if found else ""

@kbench.task(name="trick_question", store_task=False)
def trick_question(llm, question, answer) -> dict:
    reply = llm.prompt(question + RULE)
    got = final_answer(reply)
    return {"question": question, "expected": answer, "got": got, "correct": got == answer}

@kbench.task(name="Kaggle from zero: trick questions",
             description="10 short questions with one exact answer: letter counting, dates, units and arithmetic traps.")
def trick_questions(llm) -> float:
    runs = trick_question.evaluate(llm=[llm], evaluation_data=questions, n_jobs=2, timeout=180)
    rows = runs.as_dataframe().result.tolist()
    for r in rows:
        kbench.assertions.assert_true(r["correct"], expectation=f'{r["question"]} -> expected {r["expected"]}, got {r["got"]!r}')
    return sum(r["correct"] for r in rows) / len(rows)

run = trick_questions.run(kbench.llm)
print(f"{kbench.llm.name}: {run.result:.0%}")''',
})
CODES.update({
 "bm_compare": '''models = ["google/gemma-4-26b-a4b", "google/gemini-3.5-flash-lite",
          "google/gemini-3.8-flash", "anthropic/claude-opus-5-5@default"]

with kbench.client.enable_cache():
    runs = trick_question.evaluate(llm=[kbench.llms[m] for m in models],
                                   evaluation_data=questions, n_jobs=2, timeout=300)
res = runs.as_dataframe()
print(res.columns.tolist())
res.head(3)''',
})
CODES.update({"bm_sig": "import inspect\nprint(inspect.signature(kbench.llm.prompt))\nprint([k for k in inspect.signature(type(kbench.llms['anthropic/claude-opus-5-5@default']).__init__).parameters])"})
CODES.update({
 "bm_scores": '''res["model"] = res.llm.astype(str).str.replace("🤖 ", "")
res["correct"] = res.result.str.get("correct")
res["got"] = res.result.str.get("got")

print(len(res), "answers checked\\n")
scores = res.groupby("model", sort=False).correct.mean()
print(scores.map("{:.0%}".format).to_string())''',
 "bm_wrong": '''wrong = res[~res.correct][["model", "question", "answer", "got"]]
pd.set_option("display.max_colwidth", 70)
wrong''',
})
CODES.update({
 "bm_fast": '''# Same questions, but no time to think: "answer only"
FAST = "\\n\\nReply with only the answer. No explanation."

@kbench.task(name="trick_question_fast", store_task=False)
def trick_question_fast(llm, question, answer) -> dict:
    got = llm.prompt(question + FAST).strip().strip(".*$ ").lower()
    return {"question": question, "expected": answer, "got": got, "correct": got == answer}

with kbench.client.enable_cache():
    fast = trick_question_fast.evaluate(llm=[kbench.llms[m] for m in models],
                                        evaluation_data=questions, n_jobs=2, timeout=300).as_dataframe()
fast["model"] = fast.llm.astype(str).str.replace("🤖 ", "")
fast["correct"] = fast.result.str.get("correct")
fast["got"] = fast.result.str.get("got")
print(fast.groupby("model", sort=False).correct.mean().map("{:.0%}".format).to_string())''',
})
CODES.update({
 "bm_fast_wrong": '''pd.set_option("display.max_colwidth", 60)
fast[~fast.correct][["model", "question", "answer", "got"]]''',
})
CODES.update({
 "bm_fast_wrong": '''for r in fast[~fast.correct].itertuples():
    print(f"{r.model:34} expected {r.answer!r:7} got {r.got!r}")''',
})
CODES.update({"bm_choose": "%choose trick_questions"})
