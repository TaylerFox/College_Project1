import logging
import sys

from PyQt5.QtWidgets import QApplication

from ui.app import STYLE, MainWindow, login_flow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    filename="ml_studio.log",
    encoding="utf-8",
)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    while True:
        user = login_flow()
        if user is None:
            break
        window = MainWindow(user)
        window.show()
        app.exec_()
        if not window.logged_out:
            break
        window.deleteLater()
    sys.exit(0)