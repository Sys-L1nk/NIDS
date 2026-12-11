"""
Network Intrusion Detection System (NIDS) - Simple Gradio Interface
Model logic is unchanged; only the interface was simplified.
"""

import os
import pickle
from datetime import datetime

import gradio as gr
import joblib
import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

# ---------------------------------------------------------------------------
# Colors: neutral grays + one blue accent. Green / amber / red are used only
# for the verdict so the result is readable at a glance.
# ---------------------------------------------------------------------------
STATUS_COLORS = {
    "normal": "#2e7d32",
    "attack": "#b26a00",
    "anomaly": "#c62828",
}

CSS = """
.gradio-container { max-width: 1100px !important; margin: auto; }
#result-card {
    border: 1px solid #e0e0e0;
    border-left: 6px solid var(--status, #9e9e9e);
    border-radius: 8px;
    padding: 20px;
    background: #fafafa;
    color: #212121;
}
#result-card h2 { margin: 0 0 8px 0; font-size: 22px; color: var(--status, #212121); }
#result-card table { width: 100%; border-collapse: collapse; margin-top: 8px; }
#result-card td { padding: 6px 0; border-bottom: 1px solid #eeeeee; font-size: 14px; }
#result-card td:last-child { text-align: right; font-weight: 600; }
"""

# Order of the default feature set (used for the example presets)
DEFAULT_FEATURES = [
    "Destination Port", "Total Fwd Packets", "Total Length of Fwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Max", "Fwd IAT Max",
    "Fwd IAT Min", "Bwd IAT Min", "Fwd Packets/s", "PSH Flag Count",
    "ACK Flag Count", "Subflow Fwd Bytes", "act_data_pkt_fwd",
    "Idle Mean", "Idle Max", "Idle Min",
]

# Slider settings: (min, max, default, step)
FEATURE_CONFIGS = {
    "Destination Port": (1, 65535, 53, 1),
    "Total Fwd Packets": (1, 10000, 2, 1),
    "Total Length of Fwd Packets": (0, 50000000, 64, 1000),
    "Fwd Packet Length Max": (0, 50000, 32, 50),
    "Fwd Packet Length Mean": (0, 50000, 32, 50),
    "Fwd Packet Length Std": (0, 5000, 0, 50),
    "Flow Bytes/s": (0, 500000000, 1000000, 1000000),
    "Flow Packets/s": (0, 500000, 20000, 1000),
    "Flow IAT Max": (0, 50000000, 100000, 100000),
    "Fwd IAT Max": (0, 50000000, 50000, 100000),
    "Fwd IAT Min": (0, 1000000, 1, 1000),
    "Bwd IAT Min": (0, 1000000, 1, 1000),
    "Fwd Packets/s": (0, 500000, 10000, 1000),
    "PSH Flag Count": (0, 1000, 0, 1),
    "ACK Flag Count": (0, 1000, 1, 1),
    "Subflow Fwd Bytes": (0, 50000000, 64, 1000),
    "act_data_pkt_fwd": (0, 2500, 1, 1),
    "Idle Mean": (0, 50000000, 0, 100000),
    "Idle Max": (0, 50000000, 0, 100000),
    "Idle Min": (0, 50000000, 0, 100000),
}

# The few features most people need; everything else goes under "More settings"
MAIN_FEATURES = [
    "Destination Port", "Total Fwd Packets", "Total Length of Fwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s",
]

# Example traffic patterns, in DEFAULT_FEATURES order
PRESETS = {
    "Normal DNS traffic": [53, 2, 64, 32, 32, 0, 1000000, 20000, 100000, 50000, 1, 1, 10000, 0, 1, 64, 1, 0, 0, 0],
    "DDoS flood": [80, 5000, 2500000, 1500, 500, 300, 250000000, 250000, 1000, 500, 1, 1, 200000, 0, 0, 2500000, 2500, 0, 0, 0],
    "Port scan": [22, 150, 12000, 1500, 80, 200, 5000000, 50000, 50000, 50000, 100, 100, 25000, 0, 1, 12000, 75, 1000000, 5000000, 100000],
    "Brute force login": [23, 200, 16000, 800, 80, 150, 8000000, 80000, 20000, 20000, 50, 50, 40000, 1, 0, 16000, 100, 500000, 2000000, 10000],
    "Large data transfer": [443, 1000, 50000000, 50000, 50000, 1000, 100000000, 50000, 5000, 5000, 1, 1, 25000, 5, 5, 50000000, 500, 0, 0, 0],
    "Botnet command channel": [6667, 50, 5000, 500, 100, 150, 2000000, 25000, 1000000, 1000000, 1000, 1000, 12500, 2, 2, 5000, 25, 500000, 1000000, 100000],
}
CUSTOM = "Custom (use the sliders)"


class NIDSDeployer:
    """Loads the trained model and builds the web interface."""

    def __init__(self, trained_nids=None, model_path="trained_nids_simple.pkl"):
        self.model_path = model_path
        self.anomaly_threshold = 0.11817

        self.nids = self._load_trained_model(trained_nids)

        if self.nids is None:
            print("Could not load trained model. Trying to load components...")
            self._load_model_components()

        if not hasattr(self, "nids") or self.nids is None:
            print("Could not load any model. Using demo mode.")
            self._create_mock_system()

    def _load_trained_model(self, trained_nids):
        if trained_nids is not None:
            print("Using provided trained model")
            return trained_nids

        paths = [
            self.model_path,
            "saved_models/trained_nids_model.pkl",
            "trained_nids_model.pkl",
            "nids_model_simple.pkl",
        ]
        for path in paths:
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        model = pickle.load(f)
                    print(f"Loaded full model from {path}")
                    return model
                except Exception as e:
                    print(f"Could not load {path}: {e}")
        return None

    def _load_model_components(self):
        """Load scaler / label encoder / XGBoost / autoencoder from separate files."""
        if not os.path.exists("saved_models"):
            return False

        class LoadedNIDS:
            pass

        nids = LoadedNIDS()

        for prefix in ["trained_nids_model", "trained_nids", "nids_model"]:
            try:
                p = f"saved_models/{prefix}_scaler.pkl"
                if os.path.exists(p):
                    nids.scaler = joblib.load(p)

                p = f"saved_models/{prefix}_label_encoder.pkl"
                if os.path.exists(p):
                    nids.label_encoder = joblib.load(p)

                p = f"saved_models/{prefix}_xgb.model"
                if os.path.exists(p) and xgb is not None:
                    nids.xgb_model = xgb.XGBClassifier()
                    nids.xgb_model.load_model(p)

                p = f"saved_models/{prefix}_autoencoder.h5"
                if os.path.exists(p) and tf is not None:
                    nids.autoencoder = tf.keras.models.load_model(p, compile=False)

                p = f"saved_models/{prefix}_features.pkl"
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        nids.feature_names = pickle.load(f)

                p = f"saved_models/{prefix}_threshold.pkl"
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        self.anomaly_threshold = pickle.load(f)

                if (hasattr(nids, "scaler") and hasattr(nids, "feature_names")
                        and (hasattr(nids, "xgb_model") or hasattr(nids, "autoencoder"))):
                    self.nids = nids
                    print("Loaded model components")
                    return True
            except Exception as e:
                print(f"Error loading components with prefix {prefix}: {e}")
        return False

    def _create_mock_system(self):
        """Rule-based stand-in so the interface still works without a model."""

        class MockScaler:
            def transform(self, x):
                return np.array(x)

        class MockXGBModel:
            def predict(self, x):
                out = []
                for s in x:
                    if s[1] > 1000:
                        out.append(1)
                    elif s[0] in [22, 23, 3389, 5900, 5901]:
                        out.append(2)
                    else:
                        out.append(0)
                return np.array(out)

            def predict_proba(self, x):
                probs = []
                for s in x:
                    if s[1] > 1000:
                        probs.append([0.1, 0.8, 0.1])
                    elif s[0] in [22, 23, 3389, 5900, 5901]:
                        probs.append([0.2, 0.1, 0.7])
                    else:
                        probs.append([0.9, 0.05, 0.05])
                return np.array(probs)

        class MockAutoencoder:
            def predict(self, x, verbose=0):
                noise = np.random.normal(0, 0.01, x.shape)
                for i, s in enumerate(x):
                    if s[1] > 1000:
                        noise[i] += np.random.normal(0, 0.05, x.shape[1])
                return x + noise

        class MockLabelEncoder:
            classes_ = ["Normal Traffic", "DDoS Attack", "Port Scan"]

            def inverse_transform(self, labels):
                return [self.classes_[min(int(l), 2)] for l in labels]

        class MockTrainedSystem:
            def __init__(self):
                self.feature_names = list(DEFAULT_FEATURES)
                self.scaler = MockScaler()
                self.xgb_model = MockXGBModel()
                self.autoencoder = MockAutoencoder()
                self.label_encoder = MockLabelEncoder()

        self.nids = MockTrainedSystem()

    @property
    def is_demo(self):
        return "Mock" in self.nids.xgb_model.__class__.__name__ if hasattr(self.nids, "xgb_model") else False

    def predict_single_observation(self, features_dict):
        try:
            features = [features_dict.get(f, 0) for f in self.nids.feature_names]
            features_scaled = self.nids.scaler.transform(np.array(features).reshape(1, -1))

            predicted_class = "Normal Traffic"
            confidence = 1.0
            xgb_proba = np.array([1.0, 0.0, 0.0])

            if hasattr(self.nids, "xgb_model"):
                xgb_pred = self.nids.xgb_model.predict(features_scaled)[0]
                xgb_proba = self.nids.xgb_model.predict_proba(features_scaled)[0]
                if hasattr(self.nids, "label_encoder"):
                    predicted_class = self.nids.label_encoder.inverse_transform([xgb_pred])[0]
                else:
                    predicted_class = f"Class {xgb_pred}"
                confidence = float(np.max(xgb_proba))

            mse = 0.0
            is_anomaly = False
            if hasattr(self.nids, "autoencoder"):
                reconstruction = self.nids.autoencoder.predict(features_scaled, verbose=0)
                mse = float(np.mean(np.power(features_scaled - reconstruction, 2)))
                is_anomaly = mse > self.anomaly_threshold
            elif features_dict.get("Total Fwd Packets", 0) > 1000:
                is_anomaly = True
                mse = self.anomaly_threshold * 2

            if hasattr(self.nids, "label_encoder"):
                probabilities = {
                    str(self.nids.label_encoder.classes_[i]): float(p)
                    for i, p in enumerate(xgb_proba)
                }
            else:
                probabilities = {f"Class {i}": float(p) for i, p in enumerate(xgb_proba)}

            if is_anomaly:
                status, verdict = "anomaly", "Unusual traffic detected"
            elif predicted_class != "Normal Traffic":
                status, verdict = "attack", f"Known attack: {predicted_class}"
            else:
                status, verdict = "normal", "Normal traffic"

            return {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "predicted_attack": predicted_class,
                "confidence": float(confidence),
                "is_anomaly": bool(is_anomaly),
                "reconstruction_error": float(mse),
                "anomaly_threshold": float(self.anomaly_threshold),
                "status": status,
                "verdict": verdict,
                "all_probabilities": probabilities,
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": f"Prediction failed: {e}"}

    def create_result_html(self, r):
        color = STATUS_COLORS[r["status"]]
        mode = "Demo mode (no trained model loaded)" if self.is_demo else "Trained model"
        return f"""
        <div id="result-card" style="--status: {color};">
            <h2>{r['verdict']}</h2>
            <div style="color:#616161; font-size:13px;">{mode} &middot; {r['timestamp']}</div>
            <table>
                <tr><td>Predicted class</td><td>{r['predicted_attack']}</td></tr>
                <tr><td>Confidence</td><td>{r['confidence'] * 100:.1f}%</td></tr>
                <tr><td>Anomaly</td><td>{'Yes' if r['is_anomaly'] else 'No'}</td></tr>
                <tr><td>Reconstruction error</td><td>{r['reconstruction_error']:.5f} (limit {r['anomaly_threshold']:.5f})</td></tr>
            </table>
        </div>
        """

    @staticmethod
    def create_error_html(msg):
        return f"""
        <div id="result-card" style="--status: {STATUS_COLORS['anomaly']};">
            <h2>Something went wrong</h2>
            <div>{msg}</div>
        </div>
        """

    def create_gradio_interface(self):
        names = list(self.nids.feature_names)

        def make_slider(feature):
            lo, hi, default, step = FEATURE_CONFIGS.get(feature, (0, 1000000, 0, 1))
            return gr.Slider(label=feature, minimum=lo, maximum=hi, value=default, step=step)

        def analyze(*values):
            result = self.predict_single_observation(dict(zip(names, values)))
            if "error" in result:
                return self.create_error_html(result["error"]), {}
            return self.create_result_html(result), result["all_probabilities"]

        def load_preset(choice):
            if choice not in PRESETS:
                return [FEATURE_CONFIGS.get(n, (0, 1000000, 0, 1))[2] for n in names]
            lookup = dict(zip(DEFAULT_FEATURES, PRESETS[choice]))
            return [lookup.get(n, FEATURE_CONFIGS.get(n, (0, 0, 0, 1))[2]) for n in names]

        theme = gr.themes.Default(primary_hue="blue", neutral_hue="gray")

        with gr.Blocks(title="Network Intrusion Detection") as demo:
            gr.Markdown(
                "# Network Intrusion Detection\n"
                "Pick an example or set the traffic values, then click **Analyze**."
            )

            with gr.Row():
                with gr.Column(scale=1):
                    preset = gr.Dropdown(
                        choices=[CUSTOM] + list(PRESETS.keys()),
                        value=CUSTOM,
                        label="Example traffic",
                    )

                    sliders = {}
                    for f in names:
                        if f in MAIN_FEATURES:
                            sliders[f] = make_slider(f)

                    with gr.Accordion("More settings", open=False):
                        for f in names:
                            if f not in MAIN_FEATURES:
                                sliders[f] = make_slider(f)

                    inputs = [sliders[f] for f in names]
                    analyze_btn = gr.Button("Analyze", variant="primary")

                with gr.Column(scale=1):
                    result_html = gr.HTML(
                        "<div id='result-card'><h2>No result yet</h2>"
                        "Choose an example or click Analyze.</div>"
                    )
                    prob_label = gr.Label(label="Class probabilities", num_top_classes=5)

            preset.change(load_preset, inputs=preset, outputs=inputs).then(
                lambda c: None, inputs=preset
            ).then(
                analyze, inputs=inputs, outputs=[result_html, prob_label]
            )
            analyze_btn.click(analyze, inputs=inputs, outputs=[result_html, prob_label])

        demo.theme = theme
        demo.css = CSS
        return demo


def deploy_nids(trained_system=None):
    print("Deploying Network Intrusion Detection System...")
    return NIDSDeployer(trained_system).create_gradio_interface()


def save_trained_model(nids_model, filename="trained_nids_model.pkl"):
    try:
        with open(filename, "wb") as f:
            pickle.dump(nids_model, f)
        print(f"Model saved to {filename}")
        return True
    except Exception as e:
        print(f"Error saving model: {e}")
        return False


if __name__ == "__main__":
    trained_system = None
    if os.path.exists("trained_nids_simple.pkl"):
        try:
            with open("trained_nids_simple.pkl", "rb") as f:
                trained_system = pickle.load(f)
            print("Loaded trained system from trained_nids_simple.pkl")
        except Exception as e:
            print(f"Could not load trained system: {e}")

    demo = deploy_nids(trained_system)
    print("Open http://127.0.0.1:7860 in your browser (Ctrl+C to stop)")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False
    )
