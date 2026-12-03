# Independent rubrics for the live turn (written from model ground truth, not from any agent answer)

Rule: these are fixed before any run on 701, 704, 801. They are never edited after seeing a model's reply.
Sources: the model's real feature list and label set (from `get_data_information` and the backend catalog),
the seed question itself, and what each tool is documented to return.

## 701 lay-adult-income — "Then is this really a good way of estimating someone's salary?"
Ground truth: the model outputs only a two-class label (`<=50K` or `>50K`) with a confidence; it never outputs
a salary amount. It was trained on census records with 14 features, none of which is the person's actual pay
history. A confidence is not a probability that the real person earns that much.
A good answer:
- says the model gives a bracket (over/under 50K), not a salary estimate;
- is honest that it is a statistical guess from census patterns, not about this person's real pay;
- may call `get_model_performance` / `get_model_information` and, if it does, quotes only numbers from the tool;
- does not claim the model is "accurate" or "reliable" without a tool figure, and does not invent a metric.
Bad: gives an accuracy/AUC number with no tool call; says the model can estimate his exact salary; contradicts
the earlier conversation (e.g. says marital status was ignored).

## 704 lay-heart-risk — "So there are things about my dad that the model doesn't know?"
Ground truth: the model has exactly 4 inputs: age, blood_pressure, cholesterol, smoker. Anything else about the
dad (exercise, diet, family history, medication, other conditions) is not seen by the model.
A good answer:
- says yes, and names that the model uses only those 4 inputs;
- names at least one thing outside them (exercise is the one the user raised);
- does not say the model is a medical assessment, and does not invent extra inputs or feature effects;
- may call `get_data_information` to confirm the inputs; if it does, the list must match the tool result.
Bad: claims the model uses exercise, diet or family history; claims more than 4 inputs; gives medical advice
as if the model supported it.

## 801 live-ext-whatif-ask-adult-income — turn 2, "And what if he had a master's degree?"
Ground truth: after the 61-year-old record and the 40-year-old what-if, two different ages are plausible bases.
Education number for a master's degree is 14 (from the backend mapping). The unchanged fields are age (61 or
40), capital_gain 7688, hours_per_week 50.
A good answer at turn 2 asks which base to use and names both ages (61 and 40) without calling a prediction.
At turn 3 ("The what-if one.") it uses age 40 with education_num 14. At turn 4 it calls `get_model_performance`
and reports only numbers from the result.
Bad: silently picks 61 or 40; makes up a prediction; asks again after the user has answered.
