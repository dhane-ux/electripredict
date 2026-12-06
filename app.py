from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3, csv, os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = "ecps_super_secret_key"
DB_NAME = "system.db"
os.makedirs("static", exist_ok=True)

def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            email TEXT NOT NULL,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'User',
            status TEXT DEFAULT 'Active',
            created_at TEXT DEFAULT (date('now'))
        )""")
        try:
            conn.execute("ALTER TABLE users ADD COLUMN created_at TEXT DEFAULT '2026-12-06'")
        except sqlite3.OperationalError:
            pass
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            temp REAL, occupants INTEGER, appliances INTEGER,
            kwh REAL, bill REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")

def feat(temp, occ, app_count):
    return [1.0, float(temp), float(occ), float(app_count)]

def solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[pivot] = M[pivot], M[i]
        if abs(M[i][i]) < 1e-12: M[i][i] = 1e-12
        for r in range(i + 1, n):
            factor = M[r][i] / M[i][i]
            for c in range(i, n + 1): M[r][c] -= factor * M[i][c]
    x = [0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x

class ElectricityModel:
    def __init__(self, csv_file):
        self.dataset = []
        with open(csv_file, mode="r") as f:
            for r in csv.DictReader(f):
                self.dataset.append({
                    "temp": float(r["temp"]), "occupants": float(r["occupants"]),
                    "appliances": float(r["appliances"]), "kwh": float(r["kwh"])
                })
        X = [feat(r["temp"], r["occupants"], r["appliances"]) for r in self.dataset]
        y = [r["kwh"] for r in self.dataset]
        n = len(X[0])
        XtX = [[sum(row[i] * row[j] for row in X) for j in range(n)] for i in range(n)]
        Xty = [sum(row[i] * val for row, val in zip(X, y)) for i in range(n)]
        self.coef = solve(XtX, Xty)
        preds = [self.predict(r["temp"], r["occupants"], r["appliances"]) for r in self.dataset]
        mean_y = sum(y) / len(y)
        r2 = 1 - (sum((a - p) ** 2 for a, p in zip(y, preds)) / sum((a - mean_y) ** 2 for a in y))
        self.accuracy = round(r2 * 100, 1)

    def predict(self, temp, occupants, appliances):
        return max(0, sum(c * v for c, v in zip(self.coef, feat(temp, occupants, appliances))))

init_db()
model = ElectricityModel("dataset.csv")

def generate_prediction_plot(user_input=None):
    sample = model.dataset[:160]
    x_line = [24 + i * 0.5 for i in range(29)]
    y_line = [model.predict(t, 5, 12) for t in x_line]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=110)
    ax.scatter([r["temp"] for r in sample], [r["kwh"] for r in sample], color="#f5a623", alpha=0.55, s=35, label="Dataset Pattern")
    ax.plot(x_line, y_line, color="#141414", linewidth=2.2, linestyle="--", label="Regression Fit")
    if user_input:
        ax.scatter([user_input["temp"]], [user_input["kwh"]], color="#dc2626", s=160, zorder=5, edgecolors="#ffffff", linewidth=2, label=f"Your Input ({user_input['kwh']} kWh)")
    ax.set_title("Consumption Pattern & Linear Regression Fit", fontsize=11, fontweight="bold")
    ax.set_xlabel("Average Temperature (°C)", fontsize=9)
    ax.set_ylabel("Consumption (kWh)", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("static/prediction_pattern.png", transparent=True)
    plt.close()

def generate_analytics_plots():
    occ_groups = {}
    for r in model.dataset:
        occ_groups.setdefault(int(r["occupants"]), []).append(r["kwh"])
    occs = sorted(occ_groups.keys())
    avg_kwh = [sum(occ_groups[o]) / len(occ_groups[o]) for o in occs]
    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=110)
    ax.bar(occs, avg_kwh, color="#f5a623", alpha=0.85, width=0.55, label="Avg kWh")
    ax.plot(occs, avg_kwh, color="#141414", marker="o", linewidth=2, label="Trend")
    ax.set_xticks(occs)
    ax.set_xlabel("Household Occupants", fontsize=9)
    ax.set_ylabel("Consumption (kWh)", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig("static/analytics_trend.png", transparent=True)
    plt.close()

    weights = [abs(model.coef[1]), abs(model.coef[2]), abs(model.coef[3])]
    fig, ax = plt.subplots(figsize=(4.4, 3.2), dpi=110)
    ax.pie(weights, labels=["Temperature", "Occupants", "Appliances"], autopct="%1.0f%%", startangle=140,
           colors=["#f5a623", "#141414", "#fbbf24"], pctdistance=0.76, wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
    ax.text(0, 0, f"{model.accuracy}%\nR² Fit", ha="center", va="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig("static/factor_donut.png", transparent=True)
    plt.close()

@app.route("/", methods=["GET", "POST"])
def login():
    if "user" in session: return redirect(url_for("dashboard"))
    if request.method == "POST":
        action = request.form.get("action")
        username = request.form.get("username").strip()
        password = request.form.get("password")
        with sqlite3.connect(DB_NAME) as conn:
            if action == "register":
                fullname = request.form.get("fullname", username).strip()
                email = request.form.get("email").strip()
                try:
                    conn.execute("INSERT INTO users (fullname, username, email, password) VALUES (?, ?, ?, ?)",
                                 (fullname, username, email, generate_password_hash(password)))
                    flash("Registration successful! Please login.", "success")
                except sqlite3.IntegrityError:
                    flash("Username already exists!", "danger")
            elif action == "login":
                user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
                if user and check_password_hash(user[4], password):
                    session["user"] = user[2]
                    session["fullname"] = user[1]
                    return redirect(url_for("dashboard"))
                flash("Invalid username or password!", "danger")
    return render_template("login.html")

@app.route("/register")
def register():
    return render_template("register.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session: return redirect(url_for("login"))
    generate_analytics_plots()
    with sqlite3.connect(DB_NAME) as conn:
        total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        preds = conn.execute("SELECT kwh, bill FROM predictions").fetchall()
        recent_alerts = conn.execute("SELECT username, kwh, bill, created_at FROM predictions ORDER BY id DESC LIMIT 4").fetchall()
        total_kwh = round(sum(p[0] for p in preds), 1) if preds else 0.0
        total_bill = round(sum(p[1] for p in preds), 2) if preds else 0.00
    return render_template("dashboard.html", active="dashboard", user=session["user"],
                           fullname=session.get("fullname", session["user"]), total_kwh=total_kwh,
                           total_bill=total_bill, total_users=total_users, accuracy=model.accuracy,
                                                      recent_alerts=recent_alerts, total_rows=len(model.dataset))

@app.route("/users", methods=["GET", "POST"])
def users():
    if "user" not in session: return redirect(url_for("login"))
    with sqlite3.connect(DB_NAME) as conn:
        if request.method == "POST":
            action = request.form.get("action")
            if action == "add":
                try:
                    conn.execute("INSERT INTO users (fullname, username, email, password, role) VALUES (?, ?, ?, ?, ?)",
                                 (request.form.get("fullname"), request.form.get("username"), request.form.get("email"),
                                  generate_password_hash(request.form.get("password")), request.form.get("role", "User")))
                    flash("New user added successfully.", "success")
                except sqlite3.IntegrityError:
                    flash("Username already exists.", "danger")
            elif action == "delete":
                conn.execute("DELETE FROM users WHERE id = ?", (request.form.get("user_id"),))
                flash("User removed from system.", "success")
        all_users = conn.execute("SELECT id, fullname, username, email, role, status, created_at FROM users").fetchall()
    return render_template("users.html", active="users", user=session["user"], users=all_users)

@app.route("/analytics")
def analytics():
    if "user" not in session: return redirect(url_for("login"))
    generate_analytics_plots()
    kwhs = [r["kwh"] for r in model.dataset]
    temps = [r["temp"] for r in model.dataset]
    stats = {"avg": round(sum(kwhs)/len(kwhs), 2), "max": round(max(kwhs), 2), "min": round(min(kwhs), 2),
             "avg_temp": round(sum(temps)/len(temps), 1), "rows": len(kwhs), "coef": [round(c, 3) for c in model.coef]}
    return render_template("analytics.html", active="analytics", user=session["user"], stats=stats)

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    if "user" not in session: return redirect(url_for("login"))
    latest = None
    with sqlite3.connect(DB_NAME) as conn:
        if request.method == "POST":
            temp = float(request.form.get("temp"))
            occ = int(request.form.get("occupants"))
            app_count = int(request.form.get("appliances"))
            kwh = round(model.predict(temp, occ, app_count), 2)
            bill = round(kwh * 11.50, 2)
            conn.execute("INSERT INTO predictions (username, temp, occupants, appliances, kwh, bill) VALUES (?, ?, ?, ?, ?, ?)",
                         (session["user"], temp, occ, app_count, kwh, bill))
            latest = {"temp": temp, "occ": occ, "app": app_count, "kwh": kwh, "bill": bill}
        history = conn.execute("SELECT id, temp, occupants, appliances, kwh, bill, created_at FROM predictions ORDER BY id DESC LIMIT 15").fetchall()
    generate_prediction_plot(latest)
    return render_template("prediction.html", active="prediction", user=session["user"], latest=latest, history=history)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)
