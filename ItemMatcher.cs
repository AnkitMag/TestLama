using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

namespace TestLama
{
    // ─────────────────────────────────────────────────────────────────────────
    //  ItemDatabase  —  load once at startup, query at any time
    //  Replace the hard-coded list with a DB/CSV/JSON loader as needed
    // ─────────────────────────────────────────────────────────────────────────
    public sealed class ItemDatabase
    {
        // ── Canonical item names ─────────────────────────────────────────────
        // In production: load from SQL / CSV / JSON file.
        // Keep names exactly as they appear in your POS / kitchen display.
        private static readonly List<string> _items = new()
        {
            // Drinks
            "Breakfast Tea",
            "Earl Grey Tea",
            "Americano",
            "Cappuccino",
            "Flat White",
            "Latte",
            "Espresso",
            "Hot Chocolate",
            "Orange Juice",
            "Apple Juice",
            "Sparkling Water",
            "Still Water",

            // Food
            "Egg McMuffin",
            "Sausage McMuffin",
            "Bacon McMuffin",
            "Double Sausage McMuffin",
            "Big Mac",
            "Quarter Pounder",
            "McChicken",
            "Filet-O-Fish",
            "McVeggie",
            "Veggie Deluxe",
            "Crispy Chicken Sandwich",
            "Grilled Chicken Wrap",

            // Sides
            "Small Fries",
            "Medium Fries",
            "Large Fries",
            "Hash Brown",
            "Side Salad",
            "Apple Slices",

            // Meals / bundles (these are Variant / Meal values, not Targets,
            //  but you can optionally fuzzy-match them too)
            "Happy Meal",
            "Extra Value Meal",
        };

        private static ItemDatabase? _instance;
        public static ItemDatabase Instance => _instance ??= new ItemDatabase();

        // Index: normalised token-set → original name (built once)
        private readonly List<(string Original, HashSet<string> Tokens)> _index;

        private ItemDatabase()
        {
            _index = _items
                .Select(name => (name, FuzzyMatcher.Tokenise(name)))
                .ToList();
        }

        /// <summary>
        /// Finds the best matching canonical item name for a spoken / OCR string.
        /// Returns (bestMatch, score 0-1). Returns ("", 0) when nothing qualifies.
        /// </summary>
        public (string BestMatch, double Score) FindBest(string query)
        {
            if (string.IsNullOrWhiteSpace(query)) return ("", 0);

            var queryTokens = FuzzyMatcher.Tokenise(query);

            string bestName  = "";
            double bestScore = 0;

            foreach (var (original, tokens) in _index)
            {
                double score = FuzzyMatcher.Score(query, queryTokens, original, tokens);
                if (score > bestScore)
                {
                    bestScore = score;
                    bestName  = original;
                }
            }

            return (bestName, bestScore);
        }

        /// <summary>
        /// Resolves a target string: if score >= threshold return canonical name,
        /// otherwise return the original unchanged (safe fallback).
        /// </summary>
        public string Resolve(string target, double threshold = 0.45)
        {
            var (best, score) = FindBest(target);
            return score >= threshold ? best : target;
        }

        // ── Optional: reload from file at runtime ────────────────────────────
        public static void LoadFromFile(string path)
        {
            var lines = System.IO.File.ReadAllLines(path)
                             .Select(l => l.Trim())
                             .Where(l => l.Length > 0 && !l.StartsWith("#"))
                             .ToList();

            _items.Clear();
            _items.AddRange(lines);
            _instance = null;   // Force rebuild of index on next access
        }
    }


    // ─────────────────────────────────────────────────────────────────────────
    //  FuzzyMatcher  —  hybrid scorer: token overlap + normalised edit distance
    // ─────────────────────────────────────────────────────────────────────────
    public static class FuzzyMatcher
    {
        // Noise words to strip before comparison
        private static readonly HashSet<string> _stopWords = new(StringComparer.OrdinalIgnoreCase)
        {
            "a", "an", "the", "with", "without", "no", "please",
            "and", "some", "one", "two", "three", "four", "five",
        };

        // ── Tokenise a name/query into a cleaned token set ───────────────────
        public static HashSet<string> Tokenise(string text)
        {
            return Regex.Split(text.ToLowerInvariant(), @"[\s\-/]+")
                        .Select(t => Regex.Replace(t, @"[^a-z0-9]", ""))
                        .Where(t => t.Length > 1 && !_stopWords.Contains(t))
                        .ToHashSet();
        }

        /// <summary>
        /// Combined score in [0, 1].
        /// 60 % weight → Jaccard token overlap
        /// 40 % weight → normalised Levenshtein similarity
        /// </summary>
        public static double Score(
            string   query,      HashSet<string> queryTokens,
            string   candidate,  HashSet<string> candidateTokens)
        {
            // Jaccard: |intersection| / |union|
            int intersection = queryTokens.Intersect(candidateTokens).Count();
            int union        = queryTokens.Union(candidateTokens).Count();
            double jaccard   = union == 0 ? 0 : (double)intersection / union;

            // Levenshtein on lowercased full strings
            double lev = LevenshteinSimilarity(
                query.ToLowerInvariant(),
                candidate.ToLowerInvariant());

            // Bonus: if the query is a contiguous substring of the candidate
            //   (e.g. "flat white" inside "Large Flat White")
            double substringBonus = 0;
            string ql = query.ToLowerInvariant();
            string cl = candidate.ToLowerInvariant();
            if (cl.Contains(ql) || ql.Contains(cl))
                substringBonus = 0.15;

            return Math.Min(1.0, 0.60 * jaccard + 0.40 * lev + substringBonus);
        }

        // ── Standard Levenshtein, normalised to [0,1] ────────────────────────
        private static double LevenshteinSimilarity(string a, string b)
        {
            if (a == b)        return 1.0;
            if (a.Length == 0) return 0.0;
            if (b.Length == 0) return 0.0;

            int[,] dp = new int[a.Length + 1, b.Length + 1];
            for (int i = 0; i <= a.Length; i++) dp[i, 0] = i;
            for (int j = 0; j <= b.Length; j++) dp[0, j] = j;

            for (int i = 1; i <= a.Length; i++)
            for (int j = 1; j <= b.Length; j++)
            {
                int cost = a[i - 1] == b[j - 1] ? 0 : 1;
                dp[i, j] = Math.Min(
                    Math.Min(dp[i - 1, j] + 1, dp[i, j - 1] + 1),
                    dp[i - 1, j - 1] + cost);
            }

            int maxLen = Math.Max(a.Length, b.Length);
            return 1.0 - (double)dp[a.Length, b.Length] / maxLen;
        }
    }
}
