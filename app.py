"""
app.py
--------
Single Streamlit app covering the whole flow:
  1. Update User Details  -- same intake form/calculations as health_report_app.py,
     appends to user_details.csv.
  2. View Requirements & Diet Plan -- pick an existing user (their most recent
     entry), see their computed targets, generate an LP-optimized diet plan
     straight from foundation_foods_nutrient_table.csv, and see a Target vs
     Covered table.

Run with:   streamlit run app.py
Requires:   pip install streamlit pandas numpy pulp

Expects diet_model.pkl (built from the notebook's pickle cell -- contains the
"foods" DataFrame) and reads/writes user_details.csv, both in the same folder
as this script.
"""

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pulp
import streamlit as st

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "diet_model.pkl"
USER_DETAILS_PATH = SCRIPT_DIR / "user_details.csv"

st.set_page_config(page_title="Health Report & Diet Plan", layout="wide")

# =============================================================================
# 1. Health-report calculations (same logic as health_report_app.py)
# =============================================================================

ACTIVITY_FACTORS = {
    "Sedentary (little/no exercise)": 1.2,
    "Lightly active (1-3 days/week)": 1.375,
    "Moderately active (3-5 days/week)": 1.55,
    "Very active (6-7 days/week)": 1.725,
    "Extra active (hard exercise/physical job)": 1.9,
}

GOAL_ADJUSTMENTS = {
    "Lose weight": -500,
    "Maintain weight": 0,
    "Gain weight": 500,
}

GENDERS = ["Male", "Female"]


def calc_bmi(weight_kg, height_cm):
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    return round(bmi, 2), category


def calc_bmr(weight_kg, height_cm, age, gender):
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    bmr = base + 5 if gender == "Male" else base - 161
    return round(bmr, 1)


def calc_tdee(bmr, activity_label):
    return round(bmr * ACTIVITY_FACTORS[activity_label], 1)


def get_healthy_fat_range(age, gender):
    if gender == "Male":
        if age < 40:
            return 8, 19
        elif age < 60:
            return 11, 21
        else:
            return 13, 24
    else:
        if age < 40:
            return 21, 32
        elif age < 60:
            return 23, 33
        else:
            return 24, 35


def get_fat_status(body_fat_pct, lo, hi):
    if body_fat_pct < lo:
        return "Below healthy range"
    elif body_fat_pct > hi:
        return "Above healthy range"
    else:
        return "Within healthy range"


def calc_calorie_target(tdee, goal, fat_status):
    capped = False
    if goal == "Gain weight" and fat_status == "Above healthy range":
        target = tdee + 200
        capped = True
    else:
        target = tdee + GOAL_ADJUSTMENTS[goal]
    return round(target, 1), capped


def calc_protein(lbm_kg, goal, fat_status):
    if goal == "Lose weight":
        per_kg = 2.2
    elif goal == "Gain weight":
        per_kg = 2.0 if fat_status == "Above healthy range" else 1.8
    else:
        per_kg = 2.0
    return round(lbm_kg * per_kg, 1), per_kg


def calc_fat(weight_kg, calorie_target, goal, fat_status):
    if fat_status == "Above healthy range":
        pct = 0.20
    elif goal == "Gain weight":
        pct = 0.30
    elif goal == "Lose weight":
        pct = 0.25
    else:
        pct = 0.27

    fat_g = (calorie_target * pct) / 9
    fat_g = max(fat_g, 0.5 * weight_kg)  # essential-fat floor
    fat_g = round(fat_g, 1)
    actual_pct = (fat_g * 9 / calorie_target) if calorie_target > 0 else pct
    return fat_g, actual_pct


def calc_macros(weight_kg, lbm_kg, calorie_target, goal, fat_status):
    protein_g, protein_per_kg = calc_protein(lbm_kg, goal, fat_status)
    fat_g, fat_pct = calc_fat(weight_kg, calorie_target, goal, fat_status)

    protein_kcal = protein_g * 4
    fat_kcal = fat_g * 9
    carb_kcal = max(calorie_target - protein_kcal - fat_kcal, 0)
    carb_g = round(carb_kcal / 4, 1)

    fiber_g = round((calorie_target / 1000.0) * 14, 1)
    water_l = round((weight_kg * 35) / 1000.0, 2)

    return {
        "Protein_g": protein_g, "Protein_g_per_kg_LBM": protein_per_kg,
        "Fat_g": fat_g, "Fat_pct_of_calories": round(fat_pct * 100, 0),
        "Carbs_g": carb_g, "Fiber_g": fiber_g, "Water_L": water_l,
    }


def calc_micronutrients(age, gender):
    m = {}
    m["Calcium_mg"] = 1200 if age >= 51 else 1000
    m["Iron_mg"] = 8 if (gender == "Male" or age >= 51) else 18
    m["Zinc_mg"] = 11 if gender == "Male" else 8
    m["Magnesium_mg"] = (420 if age >= 31 else 400) if gender == "Male" else (320 if age >= 31 else 310)
    m["Potassium_mg"] = 3400 if gender == "Male" else 2600
    m["Sodium_mg"] = 2300
    m["VitaminA_mcg"] = 900 if gender == "Male" else 700
    m["VitaminC_mg"] = 90 if gender == "Male" else 75
    m["VitaminD_mcg"] = 20 if age >= 71 else 15
    m["VitaminB12_mcg"] = 2.4
    m["Folate_mcg"] = 400
    m["Phosphorus_mg"] = 700
    return m


def build_recommendations(bmi_category, goal, fat_status, calorie_target, capped_surplus, lo, hi):
    tips = ["NB: Not applicable for anyone with a serious/diagnosed medical condition (diabetes, high or low "
            "blood pressure, heart/kidney disease, thyroid disorders, eating disorders, pregnancy, etc.) — "
            "please consult a doctor or registered dietitian instead."]

    if bmi_category == "Underweight":
        tips.append("Your BMI suggests you are underweight — a modest calorie surplus with nutrient-dense food can help.")
    elif bmi_category == "Overweight":
        tips.append("Your BMI suggests you are overweight — a moderate, steady calorie deficit is a reasonable approach.")
    elif bmi_category == "Obese":
        tips.append("Your BMI is in the obese range — consider speaking with a healthcare provider for a tailored plan.")
    else:
        tips.append("Your BMI is in the normal range — keep maintaining balanced habits.")

    tips.append(f"A healthy body-fat range for your age and gender is roughly {lo}%-{hi}%.")

    if fat_status == "Above healthy range":
        tips.append("Your body fat is above that healthy range, so the plan favors extra protein and a controlled "
                     "calorie balance to protect muscle while nudging fat mass down.")
        if capped_surplus:
            tips.append("Since 'Gain weight' was selected while body fat is elevated, the surplus has been capped "
                         "to a small ~200 kcal/day lean surplus instead of a full bulk.")
        tips.append("Pair this with resistance training to help body composition improve rather than just body weight.")
    elif fat_status == "Below healthy range":
        tips.append("Your body fat is below the typical healthy range — make sure fat intake stays at or above the "
                     "recommended target to protect hormonal and general health.")
    else:
        tips.append("Your body fat is within a healthy range — the plan is set up to help you maintain it.")

    if goal == "Lose weight":
        tips.append("Protein is set relative to lean body mass to help preserve muscle during the deficit.")
    elif goal == "Gain weight":
        tips.append("Fat intake is kept moderate rather than high, so extra calories go more toward training and lean gain.")
    else:
        tips.append("Calories are set close to maintenance (TDEE) to help keep weight and body composition stable.")

    tips.append(f"Aim to stay close to your daily target of about {calorie_target:.0f} kcal.")
    tips.append("This report is for general guidance only and is not a substitute for professional medical or dietetic advice.")
    return tips


def save_to_csv(record: dict):
    df_new = pd.DataFrame([record])
    if USER_DETAILS_PATH.exists():
        df_existing = pd.read_csv(USER_DETAILS_PATH)
        df_out = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_out = df_new
    df_out.to_csv(USER_DETAILS_PATH, index=False)
    return USER_DETAILS_PATH


def load_users():
    if not USER_DETAILS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(USER_DETAILS_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


def latest_entry_for(name, users_df):
    matches = users_df[users_df["Name"].str.strip().str.lower() == name.strip().lower()]
    if matches.empty:
        return None
    return matches.sort_values("Timestamp", ascending=False).iloc[0]


# =============================================================================
# 2. Diet recommendation (LP, same approach as diet_recommendation_model_lp.ipynb)
# =============================================================================

DIET_HIERARCHY = {
    "vegan": {"Vegan"},
    "vegetarian": {"Vegan", "Dairy-Vegetarian"},
    "eggetarian": {"Vegan", "Dairy-Vegetarian", "Egg"},
    "non-vegetarian": {"Vegan", "Dairy-Vegetarian", "Egg", "Non-Vegetarian"},
}

FOOD_COL_MAP = {
    "Protein_g": "Protein(g)", "Fat_g": "Fat(g)",
    "Carbs_g": "Carbohydrate, by difference", "Fiber_g": "Fiber, total dietary",
    "Calcium_mg": "Calcium, Ca", "Iron_mg": "Iron, Fe", "Magnesium_mg": "Magnesium, Mg",
    "Phosphorus_mg": "Phosphorus, P", "Potassium_mg": "Potassium, K", "Zinc_mg": "Zinc, Zn",
    "VitaminA_mcg": "Vitamin A, RAE", "VitaminC_mg": "Vitamin C, total ascorbic acid",
    "VitaminD_mcg": "Vitamin D (D2 + D3)", "VitaminB12_mcg": "Vitamin B-12",
    "Folate_mcg": "Folate, total",
}

SODIUM_FOOD_COL = "Sodium, Na"

MAX_SERVINGS_PER_FOOD = 3.0     # cap any single food at 300g
CALORIE_BAND = 0.05             # +-5% around the calorie target
NUTRIENT_LOWER_FRAC = 0.90      # must reach at least 90% of each nutrient target
NUTRIENT_UPPER_FRAC = 1.30      # must not exceed 130% of each nutrient target
SODIUM_UPPER_FRAC = 1.00        # sodium: hard ceiling, no floor


def filter_by_diet(food_df, diet_pref):
    allowed = DIET_HIERARCHY[diet_pref]
    return food_df[food_df["diet_type"].isin(allowed)].reset_index(drop=True)


def generate_diet_plan(food_df, diet_pref, calorie_target, targets_by_food_col, sodium_limit):
    """targets_by_food_col: dict mapping food-table nutrient column -> target amount
    (i.e. already using FOOD_COL_MAP's values as keys)."""
    pool = filter_by_diet(food_df, diet_pref)
    pool_indexed = pool.set_index("fdc_id")
    food_ids = pool_indexed.index.tolist()

    x = {fid: pulp.LpVariable(f"x_{fid}", lowBound=0, upBound=MAX_SERVINGS_PER_FOOD) for fid in food_ids}

    nutrient_cols = ["Calories"] + list(targets_by_food_col.keys()) + [SODIUM_FOOD_COL]
    nutrient_cols = list(dict.fromkeys(nutrient_cols))  # dedupe, keep order

    def build_coeffs(col):
        vals = pool_indexed[col]
        return {fid: (0.0 if pd.isna(vals.loc[fid]) else float(vals.loc[fid])) for fid in food_ids}

    coeffs = {col: build_coeffs(col) for col in nutrient_cols}

    def nutrient_total(col):
        c = coeffs[col]
        return pulp.lpSum(x[fid] * c[fid] for fid in food_ids)

    prob = pulp.LpProblem("diet_plan", pulp.LpMinimize)
    prob += pulp.lpSum(x.values())

    cal_total = nutrient_total("Calories")
    prob += cal_total >= calorie_target * (1 - CALORIE_BAND)
    prob += cal_total <= calorie_target * (1 + CALORIE_BAND)

    for food_col, target_val in targets_by_food_col.items():
        total_expr = nutrient_total(food_col)
        prob += total_expr >= NUTRIENT_LOWER_FRAC * target_val
        prob += total_expr <= NUTRIENT_UPPER_FRAC * target_val

    prob += nutrient_total(SODIUM_FOOD_COL) <= SODIUM_UPPER_FRAC * sodium_limit

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_label = pulp.LpStatus[status]

    selected_rows = []
    for fid in food_ids:
        qty = x[fid].value()
        if qty and qty > 1e-4:
            row = pool_indexed.loc[fid].to_dict()
            row["fdc_id"] = fid
            row["grams"] = round(qty * 100, 0)
            selected_rows.append(row)

    plan_df = pd.DataFrame(selected_rows)
    if not plan_df.empty:
        cols = ["food_name", "nutrient_class", "category_name", "grams", "Calories"] + \
               list(targets_by_food_col.keys()) + [SODIUM_FOOD_COL]
        plan_df = plan_df[[c for c in cols if c in plan_df.columns]]

    totals = {col: sum((x[fid].value() or 0) * coeffs[col][fid] for fid in food_ids) for col in nutrient_cols}

    return plan_df, totals, status_label


# =============================================================================
# 3. Load the pickled food model
# =============================================================================

@st.cache_resource
def load_food_model():
    if not MODEL_PATH.exists():
        st.error(f"Could not find {MODEL_PATH.name} next to app.py. Build it from the notebook's pickle cell first.")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    return bundle["foods"]


food_df = load_food_model()

# =============================================================================
# 4. UI
# =============================================================================

st.title("Health Report & Diet Plan")

tab_update, tab_plan = st.tabs(["Update User Details", "View Requirements & Diet Plan"])

# ---- Tab 1: Update User Details --------------------------------------------
with tab_update:
    st.subheader("Enter details")

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Name", key="upd_name")
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=25, key="upd_age")
        gender = st.selectbox("Gender", GENDERS, key="upd_gender")
        weight = st.number_input("Weight (kg)", min_value=10.0, max_value=400.0, value=70.0, key="upd_weight")
    with col2:
        height = st.number_input("Height (cm)", min_value=50.0, max_value=260.0, value=170.0, key="upd_height")
        body_fat = st.number_input("Body Fat (%)", min_value=3.0, max_value=60.0, value=20.0, key="upd_bf")
        activity_label = st.selectbox("Activity Level", list(ACTIVITY_FACTORS.keys()), key="upd_activity")
        goal = st.selectbox("Goal", list(GOAL_ADJUSTMENTS.keys()), key="upd_goal")

    if st.button("Generate Report & Save", type="primary"):
        if not name.strip():
            st.error("Please enter a name.")
        else:
            bmi, bmi_category = calc_bmi(weight, height)
            bmr = calc_bmr(weight, height, age, gender)
            tdee = calc_tdee(bmr, activity_label)
            lo, hi = get_healthy_fat_range(age, gender)
            fat_status = get_fat_status(body_fat, lo, hi)
            calorie_target, capped_surplus = calc_calorie_target(tdee, goal, fat_status)
            lbm_kg = round(weight * (1 - body_fat / 100.0), 1)
            fat_mass_kg = round(weight - lbm_kg, 1)
            macros = calc_macros(weight, lbm_kg, calorie_target, goal, fat_status)
            micros = calc_micronutrients(age, gender)
            recommendations = build_recommendations(bmi_category, goal, fat_status, calorie_target,
                                                      capped_surplus, lo, hi)

            record = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Name": name, "Age": age, "Gender": gender,
                "Weight_kg": weight, "Height_cm": height, "Body_Fat_pct": body_fat,
                "Healthy_Fat_Range": f"{lo}-{hi}%", "Fat_Status": fat_status,
                "Lean_Body_Mass_kg": lbm_kg, "Fat_Mass_kg": fat_mass_kg,
                "Activity Level": activity_label, "Goal": goal,
                "BMI": bmi, "BMI_Category": bmi_category,
                "BMR_kcal": bmr, "TDEE_kcal": tdee,
                "Calorie_Target_kcal": calorie_target, "Capped_Surplus_Applied": capped_surplus,
                **macros, **micros,
            }

            save_path = save_to_csv(record)
            st.success(f"Saved to {save_path}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("BMI", f"{bmi}", bmi_category)
            c2.metric("BMR", f"{bmr:.0f} kcal")
            c3.metric("TDEE", f"{tdee:.0f} kcal")
            c4.metric("Calorie Target", f"{calorie_target:.0f} kcal")

            with st.expander("Recommendations"):
                for tip in recommendations:
                    st.markdown(f"- {tip}")

# ---- Tab 2: View Requirements & Diet Plan ----------------------------------
with tab_plan:
    users_df = load_users()

    if users_df.empty:
        st.info("No saved users yet — add one in the 'Update User Details' tab first.")
    else:
        names = sorted(users_df["Name"].dropna().unique().tolist())
        selected_name = st.selectbox("Select a user", names, key="plan_name")
        user_row = latest_entry_for(selected_name, users_df)

        st.caption(f"Using entry from {user_row['Timestamp']} for {user_row['Name']}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BMI", f"{user_row['BMI']}", user_row["BMI_Category"])
        c2.metric("BMR", f"{user_row['BMR_kcal']:.0f} kcal")
        c3.metric("TDEE", f"{user_row['TDEE_kcal']:.0f} kcal")
        c4.metric("Calorie Target", f"{user_row['Calorie_Target_kcal']:.0f} kcal")

        req_rows = [{"Nutrient": target_col, "Daily requirement": user_row[target_col]}
                    for target_col in list(FOOD_COL_MAP.keys()) + ["Sodium_mg"]]
        with st.expander("Full nutrient requirements"):
            st.dataframe(pd.DataFrame(req_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Generate diet plan")

        diet_pref = st.selectbox("Diet preference", list(DIET_HIERARCHY.keys()), key="plan_diet_pref")

        if st.button("Generate Diet Plan", type="primary"):
            targets_by_food_col = {food_col: float(user_row[target_col])
                                    for target_col, food_col in FOOD_COL_MAP.items()}
            calorie_target = float(user_row["Calorie_Target_kcal"])
            sodium_limit = float(user_row["Sodium_mg"])

            with st.spinner("Solving..."):
                plan_df, totals, status_label = generate_diet_plan(
                    food_df, diet_pref, calorie_target, targets_by_food_col, sodium_limit
                )

            if status_label != "Optimal":
                st.error(f"Solver status: {status_label}. No feasible plan found with the current bands for "
                         f"'{diet_pref}' -- this diet type may not have enough options to satisfy every "
                         f"nutrient target simultaneously.")
            else:
                st.subheader("Recommended foods")
                st.dataframe(plan_df, use_container_width=True, hide_index=True)

                csv_bytes = plan_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download plan as CSV", csv_bytes,
                                    file_name=f"diet_plan_{selected_name.replace(' ', '_')}.csv",
                                    mime="text/csv")

                st.subheader("Target vs covered")
                report_rows = []
                for food_col, target_val in targets_by_food_col.items():
                    achieved = totals[food_col]
                    pct = (achieved / target_val * 100) if target_val else float("nan")
                    report_rows.append({"Nutrient": food_col, "Target": round(target_val, 1),
                                         "Covered": round(achieved, 1), "% of target": round(pct, 1)})
                cal_pct = (totals["Calories"] / calorie_target * 100) if calorie_target else float("nan")
                report_rows.insert(0, {"Nutrient": "Calories", "Target": round(calorie_target, 1),
                                        "Covered": round(totals["Calories"], 1), "% of target": round(cal_pct, 1)})
                sodium_pct = (totals[SODIUM_FOOD_COL] / sodium_limit * 100) if sodium_limit else float("nan")
                report_rows.append({"Nutrient": "Sodium (ceiling)", "Target": round(sodium_limit, 1),
                                     "Covered": round(totals[SODIUM_FOOD_COL], 1), "% of target": round(sodium_pct, 1)})

                st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
