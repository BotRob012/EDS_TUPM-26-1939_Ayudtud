from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, SelectField
from wtforms.validators import InputRequired, Email, Length, EqualTo


class RegisterForm(FlaskForm):
    full_name = StringField(
        "Full Name",
        validators=[InputRequired(message="Full name is required."), Length(min=2, max=150)],
    )
    email = StringField(
        "Email Address",
        validators=[
            InputRequired(message="Email is required."),
            Email(message="Enter a valid email address."),
            Length(max=150),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[
            InputRequired(message="Password is required."),
            Length(min=8, max=128, message="Password must be at least 8 characters."),
        ],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            InputRequired(message="Please confirm your password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Create Account")


class LoginForm(FlaskForm):
    email = StringField(
        "Email Address",
        validators=[
            InputRequired(message="Email is required."),
            Email(message="Enter a valid email address."),
            Length(max=150),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[InputRequired(message="Password is required.")],
    )
    submit = SubmitField("Sign In")


class LogoutForm(FlaskForm):
    submit = SubmitField("Sign Out")


class PipelineRunForm(FlaskForm):
    cohort_group = SelectField(
        "Comparison Focus",
        choices=[
            ("ALL", "All Cohorts (Endurance vs. Recreational)"),
            ("ENDURANCE", "Endurance Group Highlight"),
            ("RECREATIONAL", "Recreational Group Highlight"),
        ],
        default="ALL",
    )
    submit = SubmitField("Run Analysis Pipeline")