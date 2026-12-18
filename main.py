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
    """Ошибка, которую никто не поймал: пишем в журнал и показываем окно, а не закрываем программу.
    Без этой функции PyQt5 при такой ошибке аварийно завершает всё приложение."""
    logging.getLogger("main").critical("Необработанная ошибка", exc_info=(exc_type, exc, tb))
    if threading.current_thread() is threading.main_thread():  # окна можно показывать только из главного потока
        QMessageBox.critical(None, "Ошибка", f"Произошла ошибка: {exc}\n\nПодробности в ml_studio.log")


if __name__ == "__main__":
    sys.excepthook = log_unhandled
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    while True:  # «Выйти из аккаунта» возвращает сюда, к окну входа
        user = login_flow()  # первый запуск - создать администратора, иначе - вход
        if user is None:     # окно входа закрыли - выходим без главного окна
            break
        window = MainWindow(user)
        window.show()
        app.exec_()  # работает, пока главное окно открыто
        if not window.logged_out:  # закрыли крестиком - программа завершается
            break
        window.deleteLater()  # старое окно больше не нужно
    sys.exit(0)