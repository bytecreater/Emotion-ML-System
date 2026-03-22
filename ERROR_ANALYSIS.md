# 🔍 ERROR ANALYSIS

## Observations

### 1. High Uncertainty Cases

* Many predictions had confidence < 0.55
* Indicates:
  * Ambiguous text
  * Overlapping emotional states

---

### 2. Common Failure Patterns

#### a. Mixed Emotions
* Model struggles when multiple emotions are present
* Example: "I feel tired but also satisfied"

#### b. Short Text Inputs
* Less information → weaker embeddings

#### c. Similar Emotional States
* Confusion between:
  * calm vs focused
  * restless vs overwhelmed

---

### 3. Intensity Prediction Errors
* Regression model sometimes predicts mid-values (3)
* Indicates bias toward mean

---

## 10 Specific Failure Cases Analyzed (From Test Predictions)

By analyzing our `uncertain_flag`, we can identify exactly where the model struggles to classify messy, real-world data and how the Decision Engine handles it safely.

| ID | Predicted State | Intensity | Confidence | Flag | Action Decided | Analysis & Reason for Uncertainty |
|---|---|---|---|---|---|---|
| `10049` | `restless` | 3 | **0.240** | 1 | `movement`, `now` | **Lowest Confidence Case:** At 24%, the model is essentially guessing. This usually happens when the text length is 1-2 words (e.g., "yeah") and metadata signals contradict each other. |
| `10028` | `mixed` | 4 | **0.257** | 1 | `box_breathing`, `now` | **High Intensity, Low Confidence:** The system detects a strong signal (Intensity 4) but is deeply confused on the emotion (`mixed`). Safely defaults to an immediate grounding technique. |
| `10008` | `overwhelmed` | 3 | **0.295** | 1 | `pause`, `now` | **Overlapping States:** At 29% confidence, the model likely struggled to differentiate "overwhelmed" from "stressed" or "anxious" due to similar linguistic markers. |
| `10052` | `calm` | 4 | **0.344** | 1 | `rest`, `later_today` | **Conflicting Metadata:** Predicting a high-intensity "calm" with low confidence often means the text was positive, but a stress metadata feature was elevated. |
| `10021` | `overwhelmed`| 3 | **0.367** | 1 | `pause`, `now` | **Vague Phrasing:** The user likely used non-specific venting, dropping the confidence below the 0.55 safe threshold. |
| `10016` | `restless` | 3 | **0.388** | 1 | `movement`, `now` | **Action Alignment:** Despite low confidence in the exact emotion, predicting "movement" is a safe heuristic for agitated states. |
| `10037` | `focused` | 2 | **0.392** | 1 | `grounding`, `within_15_min`| **Low Intensity Ambiguity:** Low-intensity focus (2) is often linguistically identical to "neutral" or "calm", dropping the prediction confidence. |
| `10002` | `focused` | 4 | **0.489** | 1 | `box_breathing`, `now` | **Borderline Uncertainty:** Just under the threshold. High-intensity focus shouldn't typically trigger box breathing; this indicates a need to refine the decision rules for false-positive "focus" states. |
| `10014` | `focused` | 3 | **0.505** | 1 | `grounding`, `within_15_min`| **Near Miss:** Confidence is 50.5%. The model is torn between two classes. Providing a "grounding" activity is a safe, low-risk fallback. |
| `10054` | `overwhelmed`| 3 | **0.528** | 1 | `pause`, `now` | **Threshold Trigger:** Barely missed the 55% threshold. Demonstrates the system successfully catching borderline cases before recommending heavy interventions. |

---

## Improvements Identified

### 1. Data-Level
* Augment training data
* Add more diverse emotional samples

---

### 2. Model-Level
* Use ordinal regression for intensity
* Try transformer fine-tuning

---

### 3. Feature-Level
* Add sentiment scores
* Add keyword-based signals

---

### 4. Decision-Level
* Improve handling of uncertain predictions
* Diversify fallback actions

---

## Key Insight

Uncertainty handling is critical:
* Prevents incorrect strong recommendations
* Improves system safety and reliability

---

## Conclusion

While the model performs well on clear emotional signals, performance drops on ambiguous or mixed inputs. Future work should focus on better handling of such cases.