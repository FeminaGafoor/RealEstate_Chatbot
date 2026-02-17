#!/usr/bin/env python3
"""
Test script to verify installation and setup
Run this before the demo to ensure everything works
"""

import sys
import os

def check_python_version():
    """Check Python version"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 9:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro} (OK)")
        return True
    else:
        print(f"   ✗ Python {version.major}.{version.minor} (Need 3.9+)")
        return False

def check_dependencies():
    """Check if all dependencies are installed"""
    print("\n📦 Checking dependencies...")
    
    required_packages = [
        "streamlit",
        "openai",
        "langchain",
        "faiss",
        "bs4",
        "requests",
        "dotenv"
    ]
    
    all_installed = True
    
    for package in required_packages:
        try:
            if package == "bs4":
                __import__("bs4")
            elif package == "faiss":
                __import__("faiss")
            elif package == "dotenv":
                __import__("dotenv")
            else:
                __import__(package)
            print(f"   ✓ {package}")
        except ImportError:
            print(f"   ✗ {package} (Not installed)")
            all_installed = False
    
    return all_installed

def check_env_file():
    """Check if .env file exists and has API key"""
    print("\n🔑 Checking environment configuration...")
    
    if not os.path.exists(".env"):
        print("   ✗ .env file not found")
        print("   → Create .env file and add: OPENAI_API_KEY=your-key-here")
        return False
    
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("   ✗ OPENAI_API_KEY not set in .env")
        return False
    
    if api_key == "your_openai_api_key_here":
        print("   ✗ OPENAI_API_KEY is still the example value")
        print("   → Replace with your actual OpenAI API key")
        return False
    
    print(f"   ✓ OPENAI_API_KEY is set ({api_key[:8]}...)")
    return True

def check_openai_connection():
    """Test OpenAI API connection"""
    print("\n🌐 Testing OpenAI API connection...")
    
    try:
        from openai import OpenAI
        from dotenv import load_dotenv
        load_dotenv()
        
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Simple test
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=5
        )
        
        print("   ✓ OpenAI API connection successful")
        return True
        
    except Exception as e:
        print(f"   ✗ OpenAI API error: {str(e)}")
        return False

def check_files():
    """Check if required files exist"""
    print("\n📄 Checking project files...")
    
    required_files = [
        "rem_chatbot_app.py",
        "rag_pipeline.py",
        "requirements.txt",
        "README.md"
    ]
    
    all_exist = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"   ✓ {file}")
        else:
            print(f"   ✗ {file} (Missing)")
            all_exist = False
    
    return all_exist

def main():
    """Run all checks"""
    print("=" * 60)
    print("REM Dubai Chatbot - Installation Check")
    print("=" * 60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Environment File", check_env_file),
        ("Project Files", check_files),
    ]
    
    results = {}
    
    for name, check_func in checks:
        results[name] = check_func()
    
    # Optional: OpenAI connection (requires API key)
    if results["Environment File"]:
        results["OpenAI Connection"] = check_openai_connection()
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:10} - {name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("\n🎉 All checks passed! You're ready for the demo.")
        print("\nTo run the app:")
        print("   streamlit run rem_chatbot_app.py")
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        print("\nCommon solutions:")
        print("   - Install dependencies: pip install -r requirements.txt")
        print("   - Create .env file with your OpenAI API key")
        print("   - Ensure all project files are present")
    
    print()

if __name__ == "__main__":
    main()