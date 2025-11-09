# GitHub Setup Commands

Run these commands in PowerShell to push your project to GitHub:

## Step 1: Initialize Git Repository
```powershell
git init
```

## Step 2: Add All Files
```powershell
git add .
```

## Step 3: Create Initial Commit
```powershell
git commit -m "Initial commit: CareCom Glove project"
```

## Step 4: Create GitHub Repository
1. Go to https://github.com/new
2. Create a new repository (e.g., `CareCom_Glove`)
3. **DO NOT** initialize with README, .gitignore, or license (we already have these)
4. Copy the repository URL (e.g., `https://github.com/yourusername/CareCom_Glove.git`)

## Step 5: Add Remote Repository
```powershell
git remote add origin https://github.com/yourusername/CareCom_Glove.git
```
*(Replace `yourusername/CareCom_Glove` with your actual GitHub username and repository name)*

## Step 6: Push to GitHub
```powershell
git branch -M main
git push -u origin main
```

## Alternative: If you already have a GitHub repository
If you've already created the repository on GitHub, skip Step 4 and use the repository URL you already have in Step 5.

## Notes
- The `.gitignore` file has been created to exclude large model files (.h5, .tflite), virtual environments, and other unnecessary files
- Large binary files (model weights, data files) are excluded by default
- If you need to include specific model files, modify the `.gitignore` file

## Troubleshooting

### If you get authentication errors:
```powershell
# Use GitHub CLI (if installed)
gh auth login

# Or use SSH instead of HTTPS
git remote set-url origin git@github.com:yourusername/CareCom_Glove.git
```

### If you need to update .gitignore after committing:
```powershell
git rm -r --cached .
git add .
git commit -m "Update .gitignore"
git push
```

