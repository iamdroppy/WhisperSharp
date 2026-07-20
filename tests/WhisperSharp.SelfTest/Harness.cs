namespace WhisperSharp.SelfTest;

/// <summary>A tiny dependency-free test harness so the self-test runs anywhere with no NuGet restore.</summary>
public sealed class Harness
{
    private int _passed;
    private int _failed;

    public int Failed => _failed;

    public void Check(string name, bool condition, string? detail = null)
    {
        if (condition)
        {
            _passed++;
            Console.WriteLine($"  PASS  {name}");
        }
        else
        {
            _failed++;
            string suffix = detail is null ? string.Empty : $" — {detail}";
            Console.WriteLine($"  FAIL  {name}{suffix}");
        }
    }

    public void Approx(string name, double actual, double expected, double tol)
    {
        Check(name, Math.Abs(actual - expected) <= tol, $"{actual:G6} vs {expected:G6} (tol {tol:G3})");
    }

    public void Section(string title) => Console.WriteLine($"\n[{title}]");

    public void Summary()
    {
        Console.WriteLine($"\n{_passed} passed, {_failed} failed");
    }
}
