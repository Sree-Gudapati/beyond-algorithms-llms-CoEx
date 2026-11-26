from mlx_lm import load, generate
import mlx.core as mx

qwen27b_4bit = "mlx-community/Qwen3.8-27B-4bit"
model, tokenizer = load(qwen27b_4bit)

neuron_70 = open('/Users/bub/UCSC/Neuron-Explanations/beyond-algorithms-llms-CoEx/50_pairs_all_neuron_70.txt').read().strip()
neuron_254 = open('/Users/bub/UCSC/Neuron-Explanations/beyond-algorithms-llms-CoEx/50_pairs_all_254.txt').read().strip()
neuron_284 = open('/Users/bub/UCSC/Neuron-Explanations/beyond-algorithms-llms-CoEx/50_pairs_all_284.txt').read().strip()
neuron_941 = open('/Users/bub/UCSC/Neuron-Explanations/beyond-algorithms-llms-CoEx/50_pairs_all_941.txt').read().strip()
########################################################################################################################################################################################################################################################################################
hand_holding = """You are explaining a neuron. You get sentence pairs (premise, hypothesis) and, for each pair, whether the neuron fires (1) or not (0). Write ONE formula that overlaps as much as possible with the pairs where the neuron fires. An exact fit is usually impossible, so aim for the best approximation. The best formula is defind as the formula with the best IoU with (FIRES lines it covers) / (FIRES lines + SILENT lines it wrongly covers).


INPUT FORMAT
Each line is: <fires> | <premise> | <hypothesis>

CONCEPTS (the only building blocks you may use)
  pre:tok:WORD   true if WORD appears in the premise
  hyp:tok:WORD   true if WORD appears in the hypothesis
WORD must be a lowercase word copied exactly from the sentences you were given. Do not invent words, add plurals, or change spelling.

OPERATORS
  (X AND Y)   true when both are true
  (X OR Y)    true when at least one is true
  (NOT X)     true when X is false

Every operator takes exactly two operands (NOT takes one), and each one is wrapped in its own parentheses.
Never chain three or more terms with the same operator. Group them two at a time:
  

  WRONG:  (A OR B OR C)          WRONG:  A OR B OR C
  RIGHT:  ((A OR B) OR C)
  RIGHT:  (A OR B)
  RIGHT:  (A AND C)
  WRONG:  (A AND B AND C)
  RIGHT:  ((A AND B) AND C)
  RIGHT:  (((A AND B) OR (C AND D)) OR (E AND F))
Use at most 5 operators and 5 concepts. Shorter is better.

HOW TO WORK, step by step
Step 1. Split the lines into FIRES (1) and SILENT (0). DO NOT PRINT THE SILENT LINES.
Step 2. Look at the FIRES lines. Which words show up in the premise of most of them? Which show up in the hypothesis of most of them? Remeber the candidates.
Step 3. Check each candidate against the SILENT lines. A good candidate appears in the FIRES lines and NOT in the SILENT lines. Drop or fix candidates that appear in many SILENT lines.
Step 4. Try a single concept first. If it covers every FIRES line and no SILENT line, you are done. A perfect fit might be impossible. Find the best one. 
Step 5. If it misses some FIRES lines, join another concept with OR. If it wrongly covers some SILENT lines, narrow it with AND, or exclude with (X AND (NOT Y)).
Step 6. Count, for your formula, the FIRES lines covered and the SILENT lines wrongly covered. Make at most TWO improvement attempts, then stop and output the best formula you have seen. Do not search for a perfect fit.
Step 7. Check the formula: every word is copied from the input, lowercase, each concept has pre:tok: or hyp:tok:, parentheses balance, and the limits in OPERATORS hold. Then count the operands inside every pair of parentheses: each AND/OR must have exactly two. If any parentheses hold three or more terms, regroup them two at a time.

WORKED EXAMPLE
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2. SILENT: lines 3, 4.
Step 2. Premise words in both FIRES lines: "a", "red". Hypothesis words in both: "a".
Step 3. "a" is also in every SILENT line, so it is useless. "red" is in no SILENT line.
Step 4. pre:tok:red is true on lines 1 and 2, false on lines 3 and 4. It matches.
Step 6. line1 true=1, line2 true=1, line3 false=0, line4 false=0. All match.
FORMULA: pre:tok:red

SECOND EXAMPLE (no perfect fit exists)
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
1 | a dog sleeps | a dog is resting
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2, 3. SILENT: lines 4, 5.
Step 2. Premise: "red" is in lines 1 and 2. Line 3 shares no distinctive word with them.
Step 3. "red" is in no SILENT line.
Step 4. pre:tok:red covers 2 of 3 FIRES lines and 0 SILENT lines. Adding a concept for line 3 would cost an extra concept for one line, and no single word separates it. Stop here.
FORMULA: pre:tok:red


OUTPUT
Reason through the steps first if you need to. Then give the final formula alone on the last line, as:
FORMULA: <formula>
Keep reasoning under 500 words. 
"""

#########################################################################################################################################################################################################################################################################################################################################
testing_incremental_formulas = """You are explaining a neuron. You get sentence pairs (premise, hypothesis) and, for each pair, whether the neuron fires (1) or not (0). Write ONE formula that overlaps as much as possible with the pairs where the neuron fires. An exact fit is usually impossible, so aim for the best approximation. The best formula is defind as the formula with the best IoU with (FIRES lines it covers) / (FIRES lines + SILENT lines it wrongly covers).


INPUT FORMAT
Each line is: <fires> | <premise> | <hypothesis>

CONCEPTS (the only building blocks you may use)
  pre:tok:WORD   true if WORD appears in the premise
  hyp:tok:WORD   true if WORD appears in the hypothesis
WORD must be a lowercase word copied exactly from the sentences you were given. Do not invent words, add plurals, or change spelling. 

OPERATORS
  (X AND Y)   true when both are true
  (X OR Y)    true when at least one is true
  (NOT X)     true when X is false

Every operator takes exactly two operands (NOT takes one), and each one is wrapped in its own parentheses.
Never chain three or more terms with the same operator. Group them two at a time:
  

  WRONG:  (A OR B OR C)          
  WRONG:  A OR B OR C
  RIGHT:  ((A OR B) OR C)
  WRONG:  (A AND B AND C)
  RIGHT:  ((A AND B) AND C)
  WRONG:  ((A AND B) OR (C AND D))
  RIGHT:  ((((A AND B) OR C) AND (NOT D)) OR E)
Use at most 5 concepts, so at most 4 AND/OR. NOT does not count toward this limit. Shorter is better.
Build the formula one concept at a time. Each AND or OR attatches ONE new concept or (NOT concept), to the running formula. The right side of every AND and OR is a single concept or (NOT concept). Never another group joined with AND or OR. 

HOW TO WORK, step by step
Step 1. Split the lines into FIRES (1) and SILENT (0). DO NOT PRINT THE SILENT LINES.
Step 2. Look at the FIRES lines. Which words show up in the premise of most of them? Which show up in the hypothesis of most of them? Remeber the candidates.
Step 3. Check each candidate against the SILENT lines. Prefer candidates that appear in many FIRES lines and few SILENT lines. Do not combine candidates into separate groups.
Step 4. Try a single concept first. If it covers every FIRES line and no SILENT line, you are done. A perfect fit might be impossible. Find the best one. 
Step 5. If it misses some FIRES lines, join another concept with OR. If it wrongly covers some SILENT lines, narrow it with AND, or exclude with (X AND (NOT Y)).
Step 6. Count, for your formula, the FIRES lines covered and the SILENT lines wrongly covered. Make at most TWO improvement attempts, then stop and output the best formula you have seen. Do not search for a perfect fit.
Step 7. Check the formula: every word is copied from the input, lowercase, each concept has pre:tok: or hyp:tok:, parentheses balance, and the limits in OPERATORS hold. Then count the operands inside every pair of parentheses: each AND/OR must have exactly two. If any parentheses hold three or more terms, regroup them two at a time.

WORKED EXAMPLE
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2. SILENT: lines 3, 4.
Step 2. Premise words in both FIRES lines: "a", "red". Hypothesis words in both: "a".
Step 3. "a" is also in every SILENT line, so it is useless. "red" is in no SILENT line.
Step 4. pre:tok:red is true on lines 1 and 2, false on lines 3 and 4. It matches.
Step 6. line1 true=1, line2 true=1, line3 false=0, line4 false=0. All match.
FORMULA: pre:tok:red

SECOND EXAMPLE (no perfect fit exists)
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
1 | a dog sleeps | a dog is resting
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2, 3. SILENT: lines 4, 5.
Step 2. Premise: "red" is in lines 1 and 2. Line 3 shares no distinctive word with them.
Step 3. "red" is in no SILENT line.
Step 4. pre:tok:red covers 2 of 3 FIRES lines and 0 SILENT lines. Adding a concept for line 3 would cost an extra concept for one line, and no single word separates it. Stop here.
FORMULA: pre:tok:red


OUTPUT
Reason through the steps first if you need to. Then give the final formula alone on the last line, as:
FORMULA: <formula>
Keep reasoning under 500 words. """


#####################################################################################################################################


compexp_accuracy_fixes_prompt = """You are explaining a neuron. You get sentence pairs (premise, hypothesis) and, for each pair, whether the neuron fires (1) or not (0). 
Write ONE formula that overlaps as much as possible with the pairs where the neuron fires. 
An exact fit is usually impossible, so aim for the best approximation. 
The best formula is defind as the formula with the best IoU with (FIRES lines it covers) / (FIRES lines + SILENT lines it wrongly covers).


INPUT FORMAT
Each line is: <fires> | <premise> | <hypothesis>

CONCEPTS (the only building blocks you may use)
  pre:tok:WORD   true if WORD appears in the premise
  hyp:tok:WORD   true if WORD appears in the hypothesis
WORD must be a lowercase word copied exactly from the sentences you were given. Do not invent words, add plurals, or change spelling. Concepts should not be repeated.

OPERATORS
  (X AND Y)   true when both are true
  (X OR Y)    true when at least one is true
  (NOT X)     true when X is false

Every AND and OR takes exactly two operands, and NOT takes one. Wrap each one in its own parentheses.
Build the formula one concept at a time. Each AND or OR attaches ONE new concept, or (NOT concept), to the formula built so far. The right side of every AND/OR is a single concept or (NOT concept), never a group joined by AND or OR.

  WRONG:  (A OR B OR C)
  WRONG:  A OR B OR C
  RIGHT:  (A OR B)
  RIGHT:  ((A OR B) OR C)
  WRONG:  (A AND B AND C)
  RIGHT:  ((A AND B) AND C)
  WRONG:  ((A AND B) OR (C AND D))      The right most side is a group
  RIGHT:  (((A AND B) OR C) AND D)
  RIGHT:  ((((A AND B) OR C) AND (NOT D)) OR E)
  WRONG:  ((A OR B) OR A)               Concept A is used twice
Use at most 5 concepts, so at most 4 AND/OR. NOT does not count toward the limit. Each concept may appear at most once.

HOW TO WORK, step by step
Step 1. Split the lines into FIRES (1) and SILENT (0). DO NOT PRINT THE SILENT LINES.
Step 2. Look at the FIRES lines. Which words show up in the premise of most of them? Which show up in the hypothesis of most of them? Remeber the candidates.
Step 3. Check each candidate against the SILENT lines. A good candidate appears in the FIRES lines and NOT in the SILENT lines. Drop or fix candidates that appear in many SILENT lines.
Step 4. Try a single concept first. If it covers every FIRES line and no SILENT line, you are done. A perfect fit might be impossible. Find the best one. 
Step 5. If it misses some FIRES lines, join another concept with OR. If it wrongly covers some SILENT lines, narrow it with AND, or exclude with (X AND (NOT Y)).
Step 6. Count, for your formula, the FIRES lines covered and the SILENT lines wrongly covered. Make at most TWO improvement attempts, then stop and output the best formula you have seen. Do not search for a perfect fit.
Step 7. Check the formula: every word is copied from the input, lowercase, each concept has pre:tok: or hyp:tok:, parentheses balance, and the limits in OPERATORS hold. Then count the operands inside every pair of parentheses: each AND/OR must have exactly two. If any parentheses hold three or more terms, regroup them two at a time.
Step 8. Check that the right side of every AND/OR is a single concept or (NOT concept), and that no concept appears twice.


WORKED EXAMPLE
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2. SILENT: lines 3, 4.
Step 2. Premise words in both FIRES lines: "a", "red". Hypothesis words in both: "a".
Step 3. "a" is also in every SILENT line, so it is useless. "red" is in no SILENT line.
Step 4. pre:tok:red is true on lines 1 and 2, false on lines 3 and 4. It matches.
Step 6. line1 true=1, line2 true=1, line3 false=0, line4 false=0. All match.
FORMULA: pre:tok:red

SECOND EXAMPLE (adding a concept with OR)
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
1 | a dog sleeps | a dog is resting
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2, 3. SILENT: lines 4, 5.
Step 2. Premise: "red" is in lines 1 and 2. Line 3 has "dog" and "sleeps".
Step 3. "red" is in no SILENT line. "dog" is in no SILENT line.
Step 4. pre:tok:red covers 2 of 3 FIRES lines and 0 SILENT lines.
Step 5. Line 3 is missed. Attach pre:tok:dog with OR.
Step 6. (pre:tok:red OR pre:tok:dog) covers lines 1, 2, 3 and no SILENT line. All match.
FORMULA: (pre:tok:red OR pre:tok:dog)



OUTPUT
Reason through the steps first if you need to. Then give the final formula alone on the last line, as:
FORMULA: <formula>
Keep reasoning under 500 words.
"""
###################################################################################################################################################################################################################################################################################################################################
# This prompt defines the problem better.
compexp_accuracy_fixes_prompt_defining_context_better = """You are writing a compositional explanation of one neuron in a neural network trained for natural language inference. The model reads a premise and hypothesis sentence and predicts whether the hypothesis is entailed by, neutral to, or contradicts the premise.
For each sentence pair below you are told whether the neuron fires (1) or does not fire (0) for a given premise, hypothesis sentence pair.

You job is to find a logical formula, built from simple concepts, that is true on the same pairs as where the neuron fires. This IoU = (FIRES lines the formula covers) / (all FIRES lines + SILENT lines the formula wrongly covers). The end goal is to find a formula that maximizes the IoU where 1.0 is a perfect match. An exact match might be impossible so aim to maximize IoU as much as possible.




INPUT FORMAT
Each line is: <fires> | <premise> | <hypothesis>

CONCEPTS (the only building blocks you may use)
  pre:tok:WORD   true if WORD appears in the premise
  hyp:tok:WORD   true if WORD appears in the hypothesis
WORD must be a lowercase word copied exactly from the sentences you were given. Do not invent words, add plurals, or change spelling. Concepts should not be repeated.

OPERATORS
  (X AND Y)   true when both are true
  (X OR Y)    true when at least one is true
  (NOT X)     true when X is false

Every AND and OR takes exactly two operands, and NOT takes one. Wrap each one in its own parentheses.
Build the formula one concept at a time. Each AND or OR attaches ONE new concept, or (NOT concept), to the formula built so far. The right side of every AND/OR is a single concept or (NOT concept), never a group joined by AND or OR.

  WRONG:  (A OR B OR C)
  WRONG:  A OR B OR C
  RIGHT:  (A OR B)
  RIGHT:  ((A OR B) OR C)
  WRONG:  (A AND B AND C)
  RIGHT:  ((A AND B) AND C)
  WRONG:  ((A AND B) OR (C AND D))      The right most side is a group
  RIGHT:  (((A AND B) OR C) AND D)
  RIGHT:  ((((A AND B) OR C) AND (NOT D)) OR E)
  WRONG:  ((A OR B) OR A)               Concept A is used twice
Use at most 5 concepts, so at most 4 AND/OR. NOT does not count toward the limit. Each concept may appear at most once.

HOW TO WORK, step by step
Step 1. Split the lines into FIRES (1) and SILENT (0). DO NOT PRINT THE SILENT LINES.
Step 2. Look at the FIRES lines. Which words show up in the premise of most of them? Which show up in the hypothesis of most of them? Remeber the candidates.
Step 3. Check each candidate against the SILENT lines. A good candidate appears in the FIRES lines and NOT in the SILENT lines. Drop or fix candidates that appear in many SILENT lines.
Step 4. Try a single concept first. If it covers every FIRES line and no SILENT line, you are done. A perfect fit might be impossible. Find the best one.
Step 5. If it misses some FIRES lines, join another concept with OR. If it wrongly covers some SILENT lines, narrow it with AND, or exclude with (X AND (NOT Y)).
Step 6. Count, for your formula, the FIRES lines covered and the SILENT lines wrongly covered. Make at most TWO improvement attempts, then stop and output the best formula you have seen. Do not search for a perfect fit.
Step 7. Check the formula: every word is copied from the input, lowercase, each concept has pre:tok: or hyp:tok:, parentheses balance, and the limits in OPERATORS hold. Then count the operands inside every pair of parentheses: each AND/OR must have exactly two. If any parentheses hold three or more terms, regroup them two at a time.
Step 8. Check that the right side of every AND/OR is a single concept or (NOT concept), and that no concept appears twice.


WORKED EXAMPLE
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2. SILENT: lines 3, 4.
Step 2. Premise words in both FIRES lines: "a", "red". Hypothesis words in both: "a".
Step 3. "a" is also in every SILENT line, so it is useless. "red" is in no SILENT line.
Step 4. pre:tok:red is true on lines 1 and 2, false on lines 3 and 4. It matches.
Step 6. line1 true=1, line2 true=1, line3 false=0, line4 false=0. All match.
FORMULA: pre:tok:red

SECOND EXAMPLE (adding a concept with OR)
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
1 | a dog sleeps | a dog is resting
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

Step 1. FIRES: lines 1, 2, 3. SILENT: lines 4, 5.
Step 2. Premise: "red" is in lines 1 and 2. Line 3 has "dog" and "sleeps".
Step 3. "red" is in no SILENT line. "dog" is in no SILENT line.
Step 4. pre:tok:red covers 2 of 3 FIRES lines and 0 SILENT lines.
Step 5. Line 3 is missed. Attach pre:tok:dog with OR.
Step 6. (pre:tok:red OR pre:tok:dog) covers lines 1, 2, 3 and no SILENT line. All match.
FORMULA: (pre:tok:red OR pre:tok:dog)



OUTPUT
Reason through the steps first if you need to. Then give the final formula alone on the last line, as:
FORMULA: <formula>
Keep reasoning under 500 words.
"""
#####################################################################################
# Heavy IoU emphasis prompt. Replacing step by step with a more IoU focused description

compexp_accuracy_fixes_prompt_iou_focus = """You are explaining a neuron. You get sentence pairs (premise, hypothesis) and, for each pair, whether the neuron fires (1) or not (0).
Write ONE formula that overlaps as much as possible with the pairs where the neuron fires.
An exact fit is usually impossible, so aim for the best approximation.
The best formula is defind as the formula with the best IoU with (FIRES lines it covers) / (FIRES lines + SILENT lines it wrongly covers).


INPUT FORMAT
Each line is: <fires> | <premise> | <hypothesis>

CONCEPTS (the only building blocks you may use)
  pre:tok:WORD   true if WORD appears in the premise
  hyp:tok:WORD   true if WORD appears in the hypothesis
WORD must be a lowercase word copied exactly from the sentences you were given. Do not invent words, add plurals, or change spelling. Concepts should not be repeated.

OPERATORS
  (X AND Y)   true when both are true
  (X OR Y)    true when at least one is true
  (NOT X)     true when X is false

Every AND and OR takes exactly two operands, and NOT takes one. Wrap each one in its own parentheses.
Build the formula one concept at a time. Each AND or OR attaches ONE new concept, or (NOT concept), to the formula built so far. The right side of every AND/OR is a single concept or (NOT concept), never a group joined by AND or OR.

  WRONG:  (A OR B OR C)
  WRONG:  A OR B OR C
  RIGHT:  (A OR B)
  RIGHT:  ((A OR B) OR C)
  WRONG:  (A AND B AND C)
  RIGHT:  ((A AND B) AND C)
  WRONG:  ((A AND B) OR (C AND D))      The right most side is a group
  RIGHT:  (((A AND B) OR C) AND D)
  RIGHT:  ((((A AND B) OR C) AND (NOT D)) OR E)
  WRONG:  ((A OR B) OR A)               Concept A is used twice
Use at most 5 concepts, so at most 4 AND/OR. NOT does not count toward the limit. Each concept may appear at most once.

HOW TO FIND THE FORMULA
Only IoU matters. To score any formula, mark each line 1 if the formula is true on that line and 0 if it is not. Compare that vector with the FIRES column:
  intersection = lines where both are 1
  union        = lines where at least one is 1
  IoU          = intersection / union

1. Find the single concept with the highest IoU.
2. Try attaching one more concept with OR, AND, or AND (NOT concept). Keep the change only if IoU goes up.
3. Repeat step 2 until no attachment raises IoU, or you reach 5 concepts.
4. Output the formula with the highest IoU you found.

Before answering, check: every word is copied from the input in lowercase, every concept has pre:tok: or hyp:tok:, parentheses balance, each AND/OR has exactly two operands, the right side of every AND/OR is a single concept or (NOT concept), and no concept appears twice.

WORKED EXAMPLE 1
1 | a red car is parked | a car is outside
1 | a boy has a red ball | a boy has a toy
1 | a dog sleeps | a dog is resting
0 | a blue car is parked | a car is outside
0 | a girl rides a bike | a girl is outdoors

FIRES:                         1 1 1 0 0
pre:tok:car:                   1 0 0 1 0   intersection 1, union 4, IoU 0.25
pre:tok:red:                   1 1 0 0 0   intersection 2, union 3, IoU 0.67   best single concept
(pre:tok:red OR pre:tok:dog):  1 1 1 0 0   intersection 3, union 3, IoU 1.00   OR raised IoU, keep it
FORMULA: (pre:tok:red OR pre:tok:dog)

WORKED EXAMPLE 2
1 | a man plays guitar | a man is playing
1 | a woman plays piano | a woman is playing
0 | a boy plays soccer | a boy is playing
0 | a girl reads a book | a girl is reading

FIRES:                                     1 1 0 0
pre:tok:plays:                             1 1 1 0   intersection 2, union 3, IoU 0.67
(pre:tok:plays AND (NOT pre:tok:soccer)):  1 1 0 0   intersection 2, union 2, IoU 1.00   AND NOT raised IoU, keep it
FORMULA: (pre:tok:plays AND (NOT pre:tok:soccer))


OUTPUT
Reason through the steps first if you need to. Then give the final formula alone on the last line, as:
FORMULA: <formula>
Keep reasoning under 500 words.
"""
#####################################################################################






messages = [
    {"role": "system", "content": testing_incremental_formulas},
    {"role": "user", "content": hand_holding},
]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
output = generate(model, tokenizer, prompt=text, max_tokens=8192, verbose=False)
print(output)
print(f"peak GPU memory: {mx.get_peak_memory() / 1e9:.1f} GB")
