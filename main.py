import logging
import sys
import threading

from PyQt5.QtWidgets import QApplication, QMessageBox

from ui.app import STYLE, MainWindow, login_flow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    filename="ml_studio.log",
    encoding="utf-8",
)


def log_unhandled(exc_type, exc, tb):
    logging.getLogger("main").critical("Необработанная ошибка", exc_info=(exc_type, exc, tb))
    if threading.current_thread() is threading.main_thread():
        QMessageBox.critical(None, "Ошибка", f"Произошла ошибка: {exc}\n\nПодробности в ml_studio.log")


if __name__ == "__main__":
    sys.excepthook = log_unhandled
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