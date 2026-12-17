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
    user = login_flow()  # первый запуск - создать администратора, иначе - вход
    if user is None:     # окно входа закрыли - выходим без главного окна
        sys.exit(0)
    window = MainWindow(user)
    window.show()
    sys.exit(app.exec_())