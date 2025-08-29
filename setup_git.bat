@echo off
echo Setting up Git repository for Crop Recommendation Analysis...
echo.

echo Initializing Git repository...
git init

echo.
echo Adding all files to Git...
git add .

echo.
echo Making initial commit...
git commit -m "Initial commit: Crop Recommendation Analysis with ML algorithms"

echo.
echo Git repository setup complete!
echo.
echo Next steps:
echo 1. Create a new repository on GitHub
echo 2. Add the remote origin: git remote add origin YOUR_REPO_URL
echo 3. Push to GitHub: git push -u origin main
echo.
echo Press any key to exit...
pause
