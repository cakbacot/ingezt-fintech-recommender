"""
Aplikasi Web Flask INGEZT (Information Gen Z for Invest) - Tugas Besar Pembelajaran Mesin Part 3.
Mengintegrasikan model PyTorch (.pth) dan mesin inferensi Certainty Factor (CF).
"""

import os
from flask import Flask, render_template, request, jsonify
from ingezt_core import (
    MAPPINGS,
    load_pth_bundle,
    predict_risk_profile,
    compute_cf_recommendations,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_ingezt_goodfit.pth")

app = Flask(__name__)
MODEL_BUNDLE = load_pth_bundle(MODEL_PATH)


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        mappings=MAPPINGS,
        metrics=MODEL_BUNDLE.get("metrics", {}),
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form

    try:
        jw = data["jangka_waktu_investasi"]
        lik = data["kebutuhan_likuiditas"]
        vol = data["toleransi_volatilitas"]
        ris = data["toleransi_risiko"]
        tuj = data["tujuan_investasi"]
        peng = data["pengalaman_investasi"]

        cf1_term = data.get("cf_term_1", "Yakin")
        cf2_term = data.get("cf_term_2", "Cukup Yakin")
        cf3_term = data.get("cf_term_3", "Yakin")

        cf_map = MAPPINGS["tingkat_keyakinan_term"]
        cf_values = [cf_map[cf1_term], cf_map[cf2_term], cf_map[cf3_term]]
        cf_user_avg = sum(cf_values) / len(cf_values)

        encoded_features = [
            MAPPINGS["jangka_waktu_investasi"][jw],
            MAPPINGS["kebutuhan_likuiditas"][lik],
            MAPPINGS["toleransi_volatilitas"][vol],
            MAPPINGS["toleransi_risiko"][ris],
            MAPPINGS["tujuan_investasi"][tuj],
            MAPPINGS["pengalaman_investasi"][peng],
            cf_user_avg,
        ]
    except KeyError as exc:
        return jsonify({"error": f"Input tidak valid atau tidak lengkap: {exc}"}), 400

    ml_result = predict_risk_profile(MODEL_BUNDLE, encoded_features)
    recommendations = compute_cf_recommendations(cf_values, ml_result["profil_risiko"])

    return jsonify(
        {
            "profil_risiko": ml_result["profil_risiko"],
            "probabilities": ml_result["probabilities"],
            "cf_values": cf_values,
            "cf_avg": round(cf_user_avg, 2),
            "recommendations": recommendations,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
