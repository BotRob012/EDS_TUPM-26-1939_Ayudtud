import os
from pathlib import Path
from flask import Flask, render_template, redirect, url_for, flash, request, send_from_directory, abort
from flask_login import LoginManager, login_user, login_required, logout_user, current_user

from models import db, User, AnalysisRun
from forms import RegisterForm, LoginForm, LogoutForm, PipelineRunForm
from analysis.pipeline import run_full_pipeline, TOPIC_ID, PROJECT_TITLE


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = Path(os.environ.get("DATASET_PATH", BASE_DIR / "data" / "raw" / "bio_01_heart_rate_recovery.csv"))
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"


def create_app() -> Flask:
    app = Flask(__name__, instance_relative_config=True)

    secret_key = os.environ.get("SECRET_KEY")
    if not secret_key:
        secret_key = "dev-only-secret-key-change-in-production"
    app.config["SECRET_KEY"] = secret_key

    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    db_path = Path(app.instance_path) / "app.db"
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_path}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    db.init_app(app)

    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "login"
    login_manager.login_message = "Please sign in to access the protected research view."

    @login_manager.user_loader
    def load_user(user_id: str):
        try:
            return db.session.get(User, int(user_id))
        except (ValueError, TypeError):
            return None

    with app.app_context():
        db.create_all()

    @app.route("/")
    def home():
        logout_form = LogoutForm()
        return render_template("home.html", topic_id=TOPIC_ID, project_title=PROJECT_TITLE, logout_form=logout_form)

    @app.route("/about")
    def about():
        logout_form = LogoutForm()
        return render_template("about.html", topic_id=TOPIC_ID, project_title=PROJECT_TITLE, logout_form=logout_form)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        form = RegisterForm()
        if form.validate_on_submit():
            normalized_email = form.email.data.strip().lower()
            existing = User.query.filter_by(email=normalized_email).first()
            if existing:
                flash("An account with that email address is already registered.", "error")
                return render_template("register.html", form=form, topic_id=TOPIC_ID)

            new_user = User(full_name=form.full_name.data.strip(), email=normalized_email)
            new_user.set_password(form.password.data)
            db.session.add(new_user)
            db.session.commit()
            flash("Account created successfully. Please sign in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html", form=form, topic_id=TOPIC_ID)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        form = LoginForm()
        if form.validate_on_submit():
            normalized_email = form.email.data.strip().lower()
            user = User.query.filter_by(email=normalized_email).first()
            if user and user.check_password(form.password.data):
                login_user(user)
                flash("Signed in successfully.", "success")
                next_page = request.args.get("next")
                if next_page and next_page.startswith("/"):
                    return redirect(next_page)
                return redirect(url_for("dashboard"))

            flash("Invalid email or password.", "error")

        return render_template("login.html", form=form, topic_id=TOPIC_ID)

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        form = LogoutForm()
        if not form.validate_on_submit():
            abort(400)
        logout_user()
        return render_template("logout.html", topic_id=TOPIC_ID)

    @app.route("/dashboard", methods=["GET", "POST"])
    @login_required
    def dashboard():
        run_form = PipelineRunForm()
        logout_form = LogoutForm()
        cohort_focus = "ALL"

        if run_form.validate_on_submit():
            cohort_focus = run_form.cohort_group.data

        try:
            results = run_full_pipeline(
                raw_csv_path=RAW_DATA_PATH,
                outputs_dir=OUTPUTS_DIR,
                processed_dir=PROCESSED_DIR,
                cohort_focus=cohort_focus,
            )
            audit_entry = AnalysisRun(
                topic_id=TOPIC_ID,
                filter_description=results["filter_meta"]["filter_rule"],
                raw_rows=results["load_meta"]["raw_rows"],
                filtered_rows=results["filter_meta"]["filtered_rows"],
                cleaned_rows=results["clean_meta"]["final_rows"],
                executed_by=current_user.email,
            )
            db.session.add(audit_entry)
            db.session.commit()
        except Exception as exc:
            flash(f"Pipeline execution error: {exc}", "error")
            return render_template(
                "dashboard.html",
                results=None,
                run_form=run_form,
                logout_form=logout_form,
                recent_runs=[],
            )

        recent_runs = AnalysisRun.query.order_by(AnalysisRun.executed_at.desc()).limit(5).all()
        return render_template(
            "dashboard.html",
            results=results,
            run_form=run_form,
            logout_form=logout_form,
            recent_runs=recent_runs,
        )

    @app.route("/protected-outputs/static/<path:filename>")
    @login_required
    def protected_static_graph(filename: str):
        target_dir = OUTPUTS_DIR / "static"
        if not (target_dir / filename).is_file():
            abort(404)
        return send_from_directory(target_dir, filename)

    @app.route("/protected-outputs/animations/<path:filename>")
    @login_required
    def protected_animation(filename: str):
        target_dir = OUTPUTS_DIR / "animations"
        if not (target_dir / filename).is_file():
            abort(404)
        return send_from_directory(target_dir, filename)

    @app.errorhandler(404)
    def not_found(e):
        return render_template("404.html", topic_id=TOPIC_ID), 404

    @app.errorhandler(500)
    def internal_error(e):
        db.session.rollback()
        return render_template("500.html", topic_id=TOPIC_ID), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)