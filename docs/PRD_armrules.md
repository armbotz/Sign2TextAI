Based on the transcript provided, we can extract several foundational "rules" that govern how American Sign Language (ASL) functions as a visual-gestural language. Following that is a Product Requirements Document (PRD) for a machine learning model designed to interpret these movements using MediaPipe.

### Part 1: Established Language Rules of ASL
From the instructional cues in the transcript, we can identify four core linguistic pillars:

1.  **Non-Manual Markers (NMMs):** Facial expressions are not "extra"; they are grammatical.
    * *Rule:* Questions require specific eyebrow positions (e.g., "How are you?" requires eyebrows down).
    * *Rule:* Negation requires a headshake (e.g., "Don't understand" or "Haven't").
    * *Rule:* "Attitude" or mouth morphemes define the intensity of a sign (e.g., "What's up").

2.  **Directionality & Spatial Mapping:** The direction a sign moves indicates the subject/object or the "flow" of the action.
    * *Rule:* Movement toward the body implies "self" or "arrival" (e.g., "Learn" puts info into the head, "Come" moves toward oneself).
    * *Rule:* Movement away from the body implies "outward" action (e.g., "Go" moves forward, "Teacher" gives information out).

3.  **The Five Parameters of a Sign:** Every sign is composed of specific building blocks.
    * **Handshape:** (e.g., "Y-shape" for "Oh I see", "R-shape" for "Restaurant").
    * **Location:** (e.g., "Hello" at the forehead, "Fine" at the chest).
    * **Movement:** (e.g., "Name" involves a bouncing motion).
    * **Orientation:** (e.g., "Good" moves from chin to non-dominant hand).
    * **Expression:** (As noted in NMMs).

4.  **Temporal Inflection:** The speed and tension of a movement change the meaning.
    * *Rule:* Slowing a sign down changes its degree (e.g., "Slow" can be signed "really slowly" to emphasize the need for patience).

***

### Part 2: PRD for ASL Interpretation Model (MediaPipe Ingestion)

#### **1. Product Overview**
The goal is to develop an ML model that ingests 3D landmark coordinates from MediaPipe (Hands, Holistic, and Face Mesh) to translate ASL signs into English text in real-time.



#### **2. Target Requirements**
* **Input:** MediaPipe Holistic Top-Level landmarks (468 Face landmarks, 21 Hand landmarks per hand, 33 Pose landmarks).
* **Output:** Predicted Gloss (ASL word) with a confidence score (>85% threshold).

#### **3. Functional Specifications**
| Feature | Requirement | Logic Source (from Transcript) |
| :--- | :--- | :--- |
| **Spatial Reference Tracking** | Model must establish a "Neutral Space" relative to the user's torso. | Signs like "Fine" or "Nothing" are chest-height dependent. |
| **NMM Classifier** | Face Mesh must detect eyebrow furrowing and head rotation (yaw/shake). | Differentiating "Understand" from "Don't Understand" based on head movement. |
| **Dynamic Velocity Analysis** | Model must calculate the delta of landmark movement over time. | Distinguishing "Busy" from "Really Busy" via movement speed. |
| **Contact Point Detection** | Logic to detect when Hand Landmarks intersect with Face/Torso Landmarks. | "Name" requires detecting contact between dominant and non-dominant hand landmarks. |
| **Handshape Classification** | Neural network to categorize the 21 hand landmarks into specific ASL handshapes (A, S, Y, R, etc.). | Needed for signs like "Restaurant" (R-shape) vs. "Bathroom" (T-shape). |

#### **4. Data Processing Pipeline**
1.  **Normalization:** Scale MediaPipe coordinates based on the distance between the user’s shoulders to account for varying distances from the camera.
2.  **Sequence Framing:** Use a sliding window (approx. 30–60 frames) to capture the *movement* of a sign, rather than just a static pose.
3.  **Hidden Markov Model (HMM) or LSTM:** Use a temporal-based architecture to recognize the "Start -> Middle -> End" of signs like "See you later".

#### **5. Constraints & Edge Cases**
* **Occlusion:** When one hand covers the other (e.g., "Again"), the model must rely on the trajectory of the dominant hand before the "hit" occurs.
* **Non-Dominant Variance:** The model must support both left-handed and right-handed signers by mirroring landmark data during training.
* **Lighting/Background:** MediaPipe's reliability in low light; the PRD requires a "low confidence" fallback state if landmarks jitter beyond 15%.

#### **6. Success Metrics**
* **Word Error Rate (WER):** < 10% for the 50 basic signs listed in the transcript.
* **Latency:** < 200ms from gesture completion to text display.