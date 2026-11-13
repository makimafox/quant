# Invalid prototype attempt

This attempt is preserved for audit and must not be cited as a model comparison. The EWMA state was initialized from synthetic day 0 but the implementation then jumped directly to each test origin, omitting the intervening observed days. That violated the frozen sequential EWMA baseline contract. Its saved scores and Ridge-minus-EWMA summary are invalid. Revision 2 fixes the recursion while keeping the fixture, feature, model, split, lambda, and scoring rule fixed.
