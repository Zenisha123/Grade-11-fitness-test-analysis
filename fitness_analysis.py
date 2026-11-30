import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set a clean, readable style for all graphs
sns.set_theme(style="whitegrid")

# ==========================================
# STEP 1: LOAD AND CLEAN THE DATA (TECH PART)
# ==========================================
# Load your CSV file (make sure the file name matches yours)
df = pd.read_csv("Copy of royal_academy_fitness - no names.csv")

# Strip any extra spaces from column names just in case
df.columns = df.columns.str.strip()

# Fix the two data-entry typos we spotted earlier
df["40m Sprint (seconds)"] = df["40m Sprint (seconds)"].replace(573, 5.73)
df["Plank (seconds)"] = df["Plank (seconds)"].replace(240120, 240)

# List of test columns where '0' means the student skipped the test (not a real score)
# Note: We leave 'Standing Stork Test (reps)' alone because 0 reps can be a real score
zero_is_missing = [
    "Alternate-Hand Wall-Toss Test (reps)",
    "Broad Jump (metres)",
    "Backsaver Sit and Reach (cm)",
    "40m Sprint (seconds)",
    "Ruler Drop Test (cm)",
    "Beep Test (level)",
    "Plank (seconds)",
    "Shuttle Run (seconds)"
]

# Replace 0s with NaN (blank) so they do not ruin the math averages or correlations
for col in zero_is_missing:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace(0, np.nan)

# Group by 'Stu No' so each student has ONE row with their average score across 2026
numeric_cols = [
    "BMI", "Standing Stork Test (reps)", "Alternate-Hand Wall-Toss Test (reps)",
    "Broad Jump (metres)", "Backsaver Sit and Reach (cm)", "40m Sprint (seconds)",
    "Ruler Drop Test (cm)", "Beep Test (level)", "Plank (seconds)", "Shuttle Run (seconds)"
]
student_df = df.groupby("Stu No")[numeric_cols].mean().reset_index()

print(f"Data cleaned! Total Grade 11 students analyzed: {len(student_df)}\n")

# Helper function to explain Pearson correlation (r) in simple words
def explain_r(r):
    strength = "no clear"
    if abs(r) >= 0.7:
        strength = "a strong"
    elif abs(r) >= 0.4:
        strength = "a moderate"
    elif abs(r) >= 0.2:
        strength = "a weak"
    
    direction = "positive (as one goes up, the other goes up)" if r > 0 else "negative (as one goes up, the other goes down)"
    return f"r = {r:.2f} -> This shows {strength} {direction} link."

# ========================================================
# STEP 2: SUB-QUESTION 1 - BODY COMPOSITION VS. POWER & ENDURANCE
# ========================================================
print("--- SUB-QUESTION 1: BMI vs. Sprint, Broad Jump, and Beep Test ---")
r_bmi_sprint = student_df["BMI"].corr(student_df["40m Sprint (seconds)"])
r_bmi_jump = student_df["BMI"].corr(student_df["Broad Jump (metres)"])
r_bmi_beep = student_df["BMI"].corr(student_df["Beep Test (level)"])

print("1. BMI vs. 40m Sprint:", explain_r(r_bmi_sprint))
print("   (Note: Higher sprint time means slower running.)")
print("2. BMI vs. Broad Jump:", explain_r(r_bmi_jump))
print("3. BMI vs. Beep Test:", explain_r(r_bmi_beep), "\n")

# Create a 3-panel graph for Sub-Question 1
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sns.regplot(data=student_df, x="BMI", y="40m Sprint (seconds)", ax=axes[0], color="#e74c3c")
axes[0].set_title(f"BMI vs. 40m Sprint (r = {r_bmi_sprint:.2f})")

sns.regplot(data=student_df, x="BMI", y="Broad Jump (metres)", ax=axes[1], color="#3498db")
axes[1].set_title(f"BMI vs. Broad Jump (r = {r_bmi_jump:.2f})")

sns.regplot(data=student_df, x="BMI", y="Beep Test (level)", ax=axes[2], color="#2ecc71")
axes[2].set_title(f"BMI vs. Beep Test (r = {r_bmi_beep:.2f})")

plt.tight_layout()
plt.savefig("graph1_bmi_correlations.png", dpi=300)
plt.close()

# ========================================================
# STEP 3: SUB-QUESTION 2 - COORDINATION VS. REFLEXES
# ========================================================
print("--- SUB-QUESTION 2: Ball Toss vs. Ruler Drop ---")
r_coord_reflex = student_df["Alternate-Hand Wall-Toss Test (reps)"].corr(student_df["Ruler Drop Test (cm)"])
print("Wall Toss vs. Ruler Drop:", explain_r(r_coord_reflex))
print("   (Note: Lower cm on the Ruler Drop means faster reaction time.)\n")

plt.figure(figsize=(6, 4.5))
sns.regplot(data=student_df, x="Alternate-Hand Wall-Toss Test (reps)", y="Ruler Drop Test (cm)", color="#9b59b6")
plt.title(f"Hand-Eye Coordination vs. Reflexes (r = {r_coord_reflex:.2f})")
plt.xlabel("Alternate-Hand Wall Toss (reps - higher is better)")
plt.ylabel("Ruler Drop Distance (cm - lower is faster)")
plt.tight_layout()
plt.savefig("graph2_coordination_reflexes.png", dpi=300)
plt.close()

# ========================================================
# STEP 4: SUB-QUESTION 3 - AGILITY VS. SPEED & BALANCE
# ========================================================
print("--- SUB-QUESTION 3: Shuttle Run (Agility) vs. Sprint, Balance, and Flexibility ---")
r_agil_sprint = student_df["Shuttle Run (seconds)"].corr(student_df["40m Sprint (seconds)"])
r_agil_balance = student_df["Shuttle Run (seconds)"].corr(student_df["Standing Stork Test (reps)"])
r_agil_flex = student_df["Shuttle Run (seconds)"].corr(student_df["Backsaver Sit and Reach (cm)"])

print("1. Shuttle Run vs. 40m Sprint:", explain_r(r_agil_sprint))
print("2. Shuttle Run vs. Standing Stork (Balance):", explain_r(r_agil_balance))
print("3. Shuttle Run vs. Sit & Reach (Flexibility):", explain_r(r_agil_flex), "\n")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sns.regplot(data=student_df, x="40m Sprint (seconds)", y="Shuttle Run (seconds)", ax=axes[0], color="#e67e22")
axes[0].set_title(f"Sprint vs. Agility (r = {r_agil_sprint:.2f})")

sns.regplot(data=student_df, x="Standing Stork Test (reps)", y="Shuttle Run (seconds)", ax=axes[1], color="#1abc9c")
axes[1].set_title(f"Balance vs. Agility (r = {r_agil_balance:.2f})")

sns.regplot(data=student_df, x="Backsaver Sit and Reach (cm)", y="Shuttle Run (seconds)", ax=axes[2], color="#34495e")
axes[2].set_title(f"Flexibility vs. Agility (r = {r_agil_flex:.2f})")

plt.tight_layout()
plt.savefig("graph3_agility_factors.png", dpi=300)
plt.close()

# ========================================================
# STEP 5: DOMAIN GROUPING (4 FITNESS PILLARS)
# ========================================================
print("--- DOMAIN GROUPING: Which Fitness Area Is Grade 11 Best At? ---")
# Because tests use different units (seconds, cm, reps, levels), we convert each test
# into a 0-to-100 score so we can compare them fairly!
norm_df = pd.DataFrame()

# Higher score = better tests
for col in ["Beep Test (level)", "Plank (seconds)", "Broad Jump (metres)",
            "Backsaver Sit and Reach (cm)", "Standing Stork Test (reps)",
            "Alternate-Hand Wall-Toss Test (reps)"]:
    norm_df[col] = (student_df[col] - student_df[col].min()) / (student_df[col].max() - student_df[col].min()) * 100

# Lower score = better tests (we flip these so a faster time gets a higher 0-100 score)
for col in ["40m Sprint (seconds)", "Shuttle Run (seconds)", "Ruler Drop Test (cm)"]:
    norm_df[col] = (student_df[col].max() - student_df[col]) / (student_df[col].max() - student_df[col].min()) * 100

# Group into the 4 fitness pillars
pillars = {
    "Cardio / Endurance\n(Beep Test, Plank)": norm_df[["Beep Test (level)", "Plank (seconds)"]].mean().mean(),
    "Power / Speed\n(Sprint, Jump, Agility)": norm_df[["40m Sprint (seconds)", "Broad Jump (metres)", "Shuttle Run (seconds)"]].mean().mean(),
    "Flexibility / Balance\n(Sit & Reach, Stork)": norm_df[["Backsaver Sit and Reach (cm)", "Standing Stork Test (reps)"]].mean().mean(),
    "Neuromuscular / Reflexes\n(Wall Toss, Ruler Drop)": norm_df[["Alternate-Hand Wall-Toss Test (reps)", "Ruler Drop Test (cm)"]].mean().mean()
}

for pillar, score in pillars.items():
    clean_name = pillar.replace("\n", " ")
    print(f"- {clean_name}: {score:.1f} / 100")

best_pillar = max(pillars, key=pillars.get).replace("\n", " ")
print(f"\nOverall Winner: Grade 11 performs strongest in {best_pillar}!")

# Create bar chart for the 4 pillars
plt.figure(figsize=(8, 5))
sns.barplot(x=list(pillars.keys()), y=list(pillars.values()), palette="viridis")
plt.ylim(0, 100)
plt.ylabel("Average Cohort Score (0 - 100 Scale)")
plt.title("2026 Grade 11 Overall Performance by Fitness Pillar")
plt.tight_layout()
plt.savefig("graph4_fitness_pillars.png", dpi=300)
plt.close()

print("\nAll 4 graphs have been saved as PNG images in your folder!")
