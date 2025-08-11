import sys
import math
import tempfile
import os
import pandas as pd
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QTableWidget,
    QTableWidgetItem, QMessageBox, QCheckBox
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# PDF report
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime

# ---------- HELPER: RENDER MATH (LATEX-STYLE) TO PNG IMAGE ----------
def render_math_text_to_png(math_text, filename, dpi=150, fontsize=12):
    """
    Render a LaTeX-style math string (matplotlib mathtext) to PNG.
    Returns filename.
    """
    fig = plt.figure(figsize=(0.01, 0.01), dpi=dpi)
    fig.patch.set_alpha(0.0)
    txt = fig.text(0, 0, math_text, fontsize=fontsize)
    # Draw to compute bbox
    fig.canvas.draw()
    bbox = txt.get_window_extent()
    w, h = bbox.width / dpi, bbox.height / dpi
    plt.close(fig)

    # Create correctly sized figure
    fig = plt.figure(figsize=(w + 0.1, h + 0.1), dpi=dpi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.text(0, 0, math_text, fontsize=fontsize)
    fig.savefig(filename, dpi=dpi, transparent=True, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    return filename

# ---------- MAIN APPLICATION ----------
class TraverseApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TRAVERSE ADJUSTMENT APP (VOC, Newton-Raphson)---user input format ----FROM\\t TO\\t ANGLE_D\\t ANGLE_M\\tANGLE_S\\t DISTANCE")
        self.setGeometry(100, 100, 1200, 800)

        # Data containers
        self.df = None
        self.adjusted_df = None
        self.adjusted_obs_df = None
        self.residuals_df = None
        self.std_errors_df = None
        self.error_ellipses = []
        self.unit_variance = None
        self.std_dev = None
        self.initial_coords = None  # store original (unadjusted) coordinates
        self.canvas = FigureCanvas(plt.figure())

        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        # STARTING COORDINATES INPUT
        coord_layout = QHBoxLayout()
        self.northing_input = QLineEdit()
        self.easting_input = QLineEdit()
        coord_layout.addWidget(QLabel("Start Northing (X):"))
        coord_layout.addWidget(self.northing_input)
        coord_layout.addWidget(QLabel("Start Easting (Y):"))
        coord_layout.addWidget(self.easting_input)
        layout.addLayout(coord_layout)

        # UPLOAD CSV
        btn_upload = QPushButton("Upload Traverse CSV")
        btn_upload.clicked.connect(self.upload_csv)
        layout.addWidget(btn_upload)

        # DATA TABLE
        self.table = QTableWidget()
        layout.addWidget(self.table)

        # OPTIONS
        self.chk_residuals = QCheckBox("Show Residuals")
        self.chk_ellipses = QCheckBox("Compute Error Ellipses")
        layout.addWidget(self.chk_residuals)
        layout.addWidget(self.chk_ellipses)

        # ACTION BUTTONS
        btn_adjust = QPushButton("Run Adjustment (Least Squares)")
        btn_adjust.clicked.connect(self.adjust_traverse)
        layout.addWidget(btn_adjust)

        btn_plot = QPushButton("Plot Traverse")
        btn_plot.clicked.connect(self.plot_traverse)
        layout.addWidget(btn_plot)

        btn_export = QPushButton("Export All Results")
        btn_export.clicked.connect(self.export_all)
        layout.addWidget(btn_export)

        btn_pdf = QPushButton("Generate PDF Report")
        btn_pdf.clicked.connect(self.generate_pdf_report)
        layout.addWidget(btn_pdf)

        layout.addWidget(self.canvas)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    # ---------------- CSV UPLOAD ----------------
    def upload_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV Files (*.csv)")
        if file_path:
            try:
                self.df = pd.read_csv(file_path)
                # EXPECTED COLUMNS: FROM, TO, ANGLE_D, ANGLE_M, ANGLE_S, DISTANCE
                self.table.setRowCount(len(self.df))
                self.table.setColumnCount(len(self.df.columns))
                self.table.setHorizontalHeaderLabels(self.df.columns)
                for i in range(len(self.df)):
                    for j in range(len(self.df.columns)):
                        self.table.setItem(i, j, QTableWidgetItem(str(self.df.iat[i, j])))
                QMessageBox.information(self, "CSV Loaded", f"Loaded {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to read CSV:\n{e}")

    # ---------------- UTILITY: DMS -> DECIMAL ----------------
    def dms_to_decimal(self, d, m, s):
        return d + m / 60.0 + s / 3600.0

    # ---------------- ADJUSTMENT (VOC) ----------------
    def adjust_traverse(self):
        try:
            # Read starting coordinates (Northing = X, Easting = Y)
            x0 = float(self.northing_input.text())
            y0 = float(self.easting_input.text())

            # Read measurements from dataframe
            D = self.df['ANGLE_D'].fillna(0).astype(float).tolist()
            M = self.df['ANGLE_M'].fillna(0).astype(float).tolist()
            S = self.df['ANGLE_S'].fillna(0).astype(float).tolist()
            distances = self.df['DISTANCE'].astype(float).tolist()
            n = len(distances)

            # Convert angles from DMS -> decimal degrees
            angles = [self.dms_to_decimal(D[i], M[i], S[i]) for i in range(n)]

            bearings = [angles[0]]  # initial bearing is the first angle (should be known)
            for angle in angles[1:]:
                new_bearing = (bearings[-1] + angle + 180) % 360
                bearings.append(new_bearing)

            # Forward compute coordinates (unadjusted)
            coords = [(x0, y0)]
            for i in range(n):
                theta = np.radians(bearings[i])
                dx = distances[i] * np.cos(theta)
                dy = distances[i] * np.sin(theta)
                coords.append((coords[-1][0] + dx, coords[-1][1] + dy))
            self.initial_coords = coords.copy()  # save for residual plotting

            # Misclosure (end minus start)
            fx = coords[-1][0] - x0
            fy = coords[-1][1] - y0

            # Build A and L (VOC linear system)
            A = np.zeros((2 * n, n))
            L = np.zeros((2 * n, 1))
            for i in range(n):
                theta = np.radians(bearings[i])
                A[2 * i, i] = distances[i] * np.cos(theta)
                A[2 * i + 1, i] = distances[i] * np.sin(theta)
                L[2 * i, 0] = -fx / n
                L[2 * i + 1, 0] = -fy / n

            # Weight matrix (1/d^2 for each distance, repeated for X and Y)
            P = np.diag([1.0 / (d ** 2) for d in distances for _ in (0, 1)])

            # Solve normal equations directly
            N = A.T @ P @ A
            U = A.T @ P @ L
            dx_vec = np.linalg.solve(N, U)  # distance corrections (n×1 vector)
            V = A @ dx_vec - L  # residual vector

            # Degrees of freedom and reference variance
            dof = 2 * n - n
            self.unit_variance = float((V.T @ P @ V) / dof)
            self.std_dev = math.sqrt(self.unit_variance)

            # Store residuals
            self.residuals_df = pd.DataFrame({'Residual': V.flatten()})

            # Covariance and standard errors of distance corrections
            Qxx = np.linalg.inv(N)
            std_errors = np.sqrt(np.diag(Qxx) * self.unit_variance)
            self.std_errors_df = pd.DataFrame({
                'Parameter': [f'dx{i + 1}' for i in range(n)],
                'Std Error': std_errors
            })

            # Flag 95% outliers in residuals
            threshold = 1.96 * self.std_dev
            self.residuals_df['Outlier'] = self.residuals_df['Residual'].abs() > threshold

            # Compute adjusted coordinates by applying distance corrections
            X, Y = [x0], [y0]
            for i in range(n):
                theta = np.radians(bearings[i])
                delta_d = float(dx_vec[i][0])
                dx = (distances[i] + delta_d) * np.cos(theta)
                dy = (distances[i] + delta_d) * np.sin(theta)
                X.append(X[-1] + dx)
                Y.append(Y[-1] + dy)

            self.adjusted_df = pd.DataFrame({
                'Station': list(self.df['FROM']) + [self.df['TO'].iloc[-1]],
                'X': X,
                'Y': Y
            })

            # Compute adjusted distances and bearings between stations
            adjusted_distances = []
            adjusted_bearings = []
            for i in range(len(X) - 1):
                dx_i = X[i + 1] - X[i]
                dy_i = Y[i + 1] - Y[i]
                adjusted_distances.append(math.hypot(dx_i, dy_i))
                adjusted_bearings.append((np.degrees(math.atan2(dy_i, dx_i))) % 360.0)

            self.adjusted_obs_df = pd.DataFrame({
                'From': self.df['FROM'],
                'To': self.df['TO'],
                'Adjusted Distance (m)': [round(d, 4) for d in adjusted_distances],
                'Adjusted Bearing (°)': [round(b, 4) for b in adjusted_bearings]
            })

            # Compute error ellipses for each station
            Cov_d = Qxx * self.unit_variance
            self.error_ellipses = []
            for k in range(len(self.adjusted_df)):
                Jk = np.zeros((2, n))
                for j in range(n):
                    if j < k:
                        theta_j = np.radians(bearings[j])
                        Jk[0, j] = np.cos(theta_j)
                        Jk[1, j] = np.sin(theta_j)
                Ck = Jk @ Cov_d @ Jk.T
                Ck = (Ck + Ck.T) / 2  # symmetrize
                eigvals, eigvecs = np.linalg.eigh(Ck)
                eigvals = np.clip(eigvals, 0, None)
                if eigvals.size > 0:
                    major = 2.0 * math.sqrt(eigvals.max())
                    minor = 2.0 * math.sqrt(eigvals.min())
                    max_idx = np.argmax(eigvals)
                    vec = eigvecs[:, max_idx]
                    angle_deg = math.degrees(math.atan2(vec[1], vec[0]))
                else:
                    major = minor = angle_deg = 0.0
                st = self.adjusted_df['Station'].iloc[k]
                xk = float(self.adjusted_df['X'].iloc[k])
                yk = float(self.adjusted_df['Y'].iloc[k])
                self.error_ellipses.append((st, xk, yk, major, minor, angle_deg))

            QMessageBox.information(self, "Done", "Adjustment complete — residuals, std errors and ellipses computed.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Adjustment failed:\n{e}")

    # ---------------- PLOTTING ----------------
    def plot_traverse(self):
        if self.adjusted_df is not None:
            self.canvas.figure.clf()
            ax = self.canvas.figure.add_subplot(111)
            ax.plot(self.adjusted_df['X'], self.adjusted_df['Y'], '-og', label='Adjusted Traverse')
            for _, row in self.adjusted_df.iterrows():
                ax.text(row['X'], row['Y'], f"{row['Station']}", fontsize=9)
            # Draw residual arrows if requested
            if self.chk_residuals.isChecked() and self.initial_coords:
                for (orig_x, orig_y), (_, row) in zip(self.initial_coords, self.adjusted_df.iterrows()):
                    new_x = row['X']
                    new_y = row['Y']
                    ax.annotate("", xy=(new_x, new_y), xytext=(orig_x, orig_y),
                                arrowprops=dict(arrowstyle="->", color='blue', lw=1))
            # Draw error ellipses if requested
            if self.chk_ellipses.isChecked() and self.error_ellipses:
                for (st, x, y, major, minor, angle) in self.error_ellipses:
                    ell = Ellipse((x, y), width=major, height=minor, angle=angle,
                                  edgecolor='red', facecolor='none', lw=1)
                    ax.add_patch(ell)
            ax.set_title("Adjusted Traverse (red ellipses = error ellipses)")
            ax.set_xlabel("Northing (X)")
            ax.set_ylabel("Easting (Y)")
            ax.axis('equal')
            ax.grid(True)
            self.canvas.draw()

    # ---------------- PDF REPORT GENERATION ----------------
    def generate_pdf_report(self):
        try:
            if self.adjusted_df is None:
                QMessageBox.warning(self, "No Data", "Run adjustment first.")
                return

            filename = QFileDialog.getSaveFileName(self, "Save Report", "Traverse_Adjustment_Report.pdf", "PDF Files (*.pdf)")[0]
            if not filename:
                return

            doc = SimpleDocTemplate(filename, pagesize=A4,
                                    rightMargin=30, leftMargin=30, topMargin=30, bottomMargin=30)
            styles = getSampleStyleSheet()
            elements = []

            # Title and metadata
            title = "TRAVERSE ADJUSTMENT REPORT"
            subtitle = "GE 392 Practical — Topographical Mapping"
            author = "Prepared by: Group Three"
            report_date = datetime.now().strftime("%B %d, %Y")
            elements.append(Spacer(1, 60))
            elements.append(Paragraph(title, styles['Title']))
            elements.append(Spacer(1, 12))
            elements.append(Paragraph(subtitle, styles['Heading2']))
            elements.append(Spacer(1, 12))
            elements.append(Paragraph(author, styles['Normal']))
            elements.append(Paragraph(f"Date: {report_date}", styles['Normal']))
            elements.append(PageBreak())

            # Summary interpretation
            tor_note = (
                "<b>TOR Compliance Summary:</b><br/>"
                "This report uses Least Squares (LS) with the Variation of Coordinates (VOC) formulation "
                "to adjust the traverse. Initial observation weights were derived from measured distances "
                "(1/distance^2) and the final unit variance was used to scale uncertainties. "
                "The report contains adjusted coordinates, adjusted observations, residuals, standard errors, "
                "95% outlier detection, and error ellipses for each station."
            )
            elements.append(Paragraph(tor_note, styles['Normal']))
            elements.append(Spacer(1, 12))
            interpret_text = (
                "<b>Interpretation (Summary):</b><br/>"
                "<ul>"
                "<li>The <b>green line</b> / points show the adjusted traverse.</li>"
                "<li>The <b>red ellipses</b> show positional uncertainty (2×√(eigenvalue) diameters).</li>"
                "<li>Outliers: Residuals beyond ±1.96σ₀ are flagged in the table.</li>"
                "</ul>"
            )
            elements.append(Paragraph(interpret_text, styles['Normal']))
            elements.append(Spacer(1, 12))

            # Mathematical formulae images
            elements.append(Paragraph("Mathematical Formulae Used", styles['Heading2']))
            tmp_math_images = []
            formulas = [
                r"$\sigma_0^2 = \dfrac{v^T P v}{\nu}$ (Unit variance; ν = dof)",
                r"$v = A\hat{x} - L$ (Residuals)",
                r"$N = A^T P A,\;U = A^T P L,\;\hat{x} = N^{-1} U$ (Normal equations)",
                r"$C_k = J_k \Sigma_d J_k^T$ (Station covariance via Jacobian)",
                r"Ellipse diameters = $2\sqrt{\lambda_i}$ (eigenvalues of $C_k$)"
            ]
            for fm in formulas:
                tmpf = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
                render_math_text_to_png(fm, tmpf.name, dpi=200, fontsize=12)
                tmp_math_images.append(tmpf.name)
                elements.append(RLImage(tmpf.name, width=450, height=30))
                elements.append(Spacer(1, 6))
            elements.append(PageBreak())

            # Tables for results
            def add_df_as_table(title, df):
                elements.append(Paragraph(title, styles['Heading2']))
                data = [df.columns.tolist()] + df.round(6).values.tolist()
                table = Table(data, hAlign='LEFT')
                table.setStyle(TableStyle([
                    ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
                    ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
                    ('ALIGN', (1,1), (-1,-1), 'RIGHT'),
                ]))
                elements.append(table)
                elements.append(Spacer(1, 12))

            if self.adjusted_df is not None:
                add_df_as_table("Adjusted Coordinates", self.adjusted_df)
            if self.adjusted_obs_df is not None:
                add_df_as_table("Adjusted Observations", self.adjusted_obs_df)
            if self.residuals_df is not None:
                add_df_as_table("Residuals and Outlier Detection", self.residuals_df)
            if self.std_errors_df is not None:
                add_df_as_table("Standard Errors of Unknowns (dx)", self.std_errors_df)

            # Unit variance & sigma0
            elements.append(Paragraph("Unit Variance and Reference Standard Deviation", styles['Heading2']))
            elements.append(Paragraph(f"Unit Variance (σ₀²): {self.unit_variance:.6e}", styles['Normal']))
            elements.append(Paragraph(f"Reference Std Dev (σ₀): {self.std_dev:.6e} m", styles['Normal']))
            elements.append(Spacer(1, 12))

            # Error ellipse parameters
            if self.error_ellipses:
                elements.append(Paragraph("Error Ellipse Parameters (per station)", styles['Heading2']))
                ee_data = [["Station", "X", "Y", "Semi-major (m)", "Semi-minor (m)", "Orientation (°)"]]
                for (st, x, y, major, minor, angle) in self.error_ellipses:
                    ee_data.append([str(st), round(x,4), round(y,4),
                                     round(major,6), round(minor,6), round(angle,2)])
                ee_table = Table(ee_data, hAlign='LEFT')
                ee_table.setStyle(TableStyle([
                    ('GRID', (0,0), (-1,-1), 0.5, colors.black),
                    ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
                    ('ALIGN', (1,1), (-1,-1), 'RIGHT'),
                ]))
                elements.append(ee_table)
                elements.append(Spacer(1, 12))

            # Plot images (traverse and ellipses)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmpfile:
                fig = plt.figure(figsize=(6,4))
                ax = fig.add_subplot(111)
                ax.plot(self.adjusted_df['X'], self.adjusted_df['Y'], '-og')
                for _, row in self.adjusted_df.iterrows():
                    ax.text(row['X'], row['Y'], f"{row['Station']}", fontsize=9)
                ax.set_title("Adjusted Traverse")
                ax.set_xlabel("Northing (X)")
                ax.set_ylabel("Easting (Y)")
                ax.grid(True); ax.axis('equal')
                fig.savefig(tmpfile.name, bbox_inches='tight', dpi=150)
                plt.close(fig)
                elements.append(Paragraph("Adjusted Traverse Plot", styles['Heading2']))
                elements.append(RLImage(tmpfile.name, width=450, height=320))
                elements.append(Spacer(1, 12))

            if self.error_ellipses:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmpfile2:
                    fig2 = plt.figure(figsize=(6,4))
                    ax2 = fig2.add_subplot(111)
                    ax2.plot(self.adjusted_df['X'], self.adjusted_df['Y'], '-og')
                    for (st, x, y, major, minor, angle) in self.error_ellipses:
                        ell = Ellipse((x, y), width=major, height=minor, angle=angle,
                                      edgecolor='red', facecolor='none', lw=1)
                        ax2.add_patch(ell)
                        ax2.text(x, y, str(st), fontsize=8)
                    ax2.set_title("Error Ellipses ")
                    ax2.set_xlabel("Northing (X)"); ax2.set_ylabel("Easting (Y)")
                    ax2.grid(True); ax2.axis('equal')
                    fig2.savefig(tmpfile2.name, bbox_inches='tight', dpi=150)
                    ax2.text(0.5, 1.05, "Red ellipses = positional uncertainty (error ellipses)",
                   fontsize=9, color='red', ha='center', transform=ax2.transAxes)

                    plt.close(fig2)
                    elements.append(Paragraph("Error Ellipses Plot", styles['Heading2']))
                    elements.append(RLImage(tmpfile2.name, width=450, height=320))
                    elements.append(Spacer(1, 12))

                

                # -- Insert your new plot here: ellipse diameter bar chart --
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmpfile3:
                    fig3, ax3 = plt.subplots(figsize=(7, 4))
                    stations = [e[0] for e in self.error_ellipses]
                    major_diams = [e[3] for e in self.error_ellipses]
                    minor_diams = [e[4] for e in self.error_ellipses]
                    width = 0.35
                    ind = np.arange(len(stations))
                    ax3.bar(ind - width/2, major_diams, width, label='Semi-major axis diameter')
                    ax3.bar(ind + width/2, minor_diams, width, label='Semi-minor axis diameter')
                    ax3.set_xticks(ind)
                    ax3.set_xticklabels(stations, rotation=45)
                    ax3.set_ylabel("Diameter (m)")
                    ax3.set_title("Error Ellipse Diameters (Semi-major and Semi-minor)")
                    ax3.legend()
                    ax3.grid(True, axis='y', linestyle='--', alpha=0.7)
                    fig3.tight_layout()
                    fig3.savefig(tmpfile3.name, bbox_inches='tight', dpi=150)

                    plt.close(fig3)
                    elements.append(Paragraph("Error Ellipse Diameters", styles['Heading2']))
                    elements.append(RLImage(tmpfile3.name, width=450, height=320))
                    elements.append(Spacer(1, 12))

            # Interpretation notes
            elements.append(Paragraph("Interpretation & Notes", styles['Heading2']))
            notes = (
                "<b>Red ellipses</b> show propagated coordinate uncertainty (2×√(eigenvalue) diameters).<br/>"
                "<b>Calculations:</b> A, L from bearings/distances; N=AᵀPA, U=AᵀPL, x=N⁻¹U; "
                "Residuals v=A·x–L; σ₀² = vᵀPv/ν; Std. errors from diag(N⁻¹)·σ₀².<br/>"
            )
            elements.append(Paragraph(notes, styles['Normal']))

            # Build PDF
            doc.build(elements)

            # Clean up temp images
            for p in tmp_math_images:
                try: os.remove(p)
                except: pass

            QMessageBox.information(self, "PDF Export", f"Report saved to {filename}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export PDF:\\n{e}")

    # ---------------- EXPORT CSVs ----------------
    def export_all(self):
        if self.adjusted_df is not None:
            coords_path, _ = QFileDialog.getSaveFileName(self, "Save Coordinates", "adjusted_coordinates.csv", "CSV Files (*.csv)")
            if coords_path: self.adjusted_df.to_csv(coords_path, index=False)
        if self.residuals_df is not None:
            res_path, _ = QFileDialog.getSaveFileName(self, "Save Residuals", "residuals.csv", "CSV Files (*.csv)")
            if res_path: self.residuals_df.to_csv(res_path, index=False)
        if self.adjusted_obs_df is not None:
            obs_path, _ = QFileDialog.getSaveFileName(self, "Save Adjusted Observations", "adjusted_observations.csv", "CSV Files (*.csv)")
            if obs_path: self.adjusted_obs_df.to_csv(obs_path, index=False)

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = TraverseApp()
    win.show()
    sys.exit(app.exec())
