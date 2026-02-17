@echo off
setlocal

if "%1"=="" (
    echo Please provide your GitHub repository URL as an argument.
    echo Usage: push_to_github.bat https://github.com/YourUsername/YourRepo.git
    exit /b 1
)

set REPO_URL=%1

echo Setting remote origin to %REPO_URL%...
git remote add origin %REPO_URL%
if %errorlevel% neq 0 (
    echo Remote origin already exists or error occurred. Updating origin...
    git remote set-url origin %REPO_URL%
)

echo Renaming branch to main...
git branch -M main

echo Pushing to GitHub...
git push -u origin main

echo Done!
pause
