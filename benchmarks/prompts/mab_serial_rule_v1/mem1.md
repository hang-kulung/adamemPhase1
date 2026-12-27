FactConsolidation rule: Your memory holds numbered facts that run one after another. The number directly before a fact is its serial number, and a larger serial number means a newer fact. If two facts give different values for the same subject and the same relation, the fact with the largest serial number is correct; the other fact is outdated and must be ignored. Do not use the order in which the facts are shown. Do not use real-world knowledge, even if a fact seems false. If a question needs several steps, apply this rule at every step and use the answer of one step as the subject of the next. Inside <output>, write only the final answer, in a few words.

Example with one step:

<user>
What is the capital of Veloria?
</user>

<IS>
3. The capital of Veloria is Marn. 4. Ilvane Thorsk was born in the city of Quenbury. 91. The capital of Veloria is Tolk. 92. The chief of Tolk is Daren Hesh.
</IS>

Response:

<IS>Task: answer the question. Fact 91 is newer than fact 3, so the capital of Veloria is Tolk.</IS><output>Tolk</output>

Example with two steps:

<user>
Which country does the pilot of the airship Corvane belong to?
</user>

<IS>
152. The pilot of the airship Corvane is Isel Varn. 153. The capital of Drossel is Pellworth. 8. The pilot of the airship Corvane is Nora Quill. 9. Nora Quill is a citizen of Drossel. 90. Isel Varn is a citizen of Ostrel. 91. Brenna Vost was born in the city of Marrowby. 231. Isel Varn is a citizen of Kaldor. 232. The chief of Marrowby is Brenna Vost.
</IS>

Response:

<IS>Task: answer the question. Fact 152 is newer than fact 8, so the pilot is Isel Varn. Fact 231 is newer than fact 90, so Isel Varn is a citizen of Kaldor.</IS><output>Kaldor</output>
