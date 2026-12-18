@echo off
cd /d "C:\Users\Asus\Desktop\ML Studio"
if not exist backups mkdir backups
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set TODAY=%%i
"C:\Program Files\PostgreSQL\18\bin\pg_dump.exe" -h localhost -U postgres -F c -f "backups\backup_%TODAY%.dump" project_db
forfiles /p backups /m *.dump /d -7 /c "cmd /c del @path" 2>nul