from pathlib import Path
p=Path('python/lcbinint/__init__.py');s=p.read_text()
s=s.replace('    SUPPORT_UNPROVEN = 2\n','    SUPPORT_UNPROVEN = 2\n    COVERAGE_UNCERTIFIED = 3\n',1)
s=s.replace('    diagnostics: object = None\n','    diagnostics: object = None\n    seed_support_proven: object = None\n    frontier_discovery_completed: object = None\n    support_required: object = None\n',1)
s=s.replace('    @property\n    def unconverged_indices(self):','    @property\n    def all_values_converged(self):\n        """Whether every value met its integration budget, independently of coverage."""\n        import numpy as np\n\n        return self.value_converged is not None and bool(\n            np.all(np.asarray(self.value_converged))\n        )\n\n    @property\n    def unconverged_indices(self):',1)
s=s.replace('            self.SUPPORT_UNPROVEN: "support_unproven",','            self.SUPPORT_UNPROVEN: "support_unproven",\n            self.COVERAGE_UNCERTIFIED: "coverage_uncertified",',1)
s=s.replace('            self.support_certified,\n        )','            self.support_certified,\n            self.seed_support_proven,\n            self.frontier_discovery_completed,\n            self.support_required,\n        )',1)
s=s.replace('        times, magnifications, status, gradients, gradient_valid, converged, support = children','        (times, magnifications, status, gradients, gradient_valid, converged,\n         support, seeds, discovery, required) = children',1)
s=s.replace('            support_certified=support,\n        )','            support_certified=support,\n            seed_support_proven=seeds,\n            frontier_discovery_completed=discovery,\n            support_required=required,\n        )',1)
old='''            support_failed = integrated & ~support
            raw["value_fallback_used"] = np.zeros(values.shape, dtype=bool)'''
new='''            value_converged = np.asarray(raw["value_converged"], dtype=bool).reshape(-1)
            value_converged = value_converged & np.isfinite(values)
            seeds = np.asarray(raw["seed_support_proven"], dtype=bool).reshape(-1)
            discovery = np.asarray(raw["frontier_discovery_completed"], dtype=bool).reshape(-1)
            raw["value_fallback_used"] = np.zeros(values.shape, dtype=bool)'''
assert old in s;s=s.replace(old,new,1)
old='''                converged,
                LightCurveInfo.OK,
                np.where(
                    support_failed,
                    LightCurveInfo.SUPPORT_UNPROVEN,
                    LightCurveInfo.UNCONVERGED,
                ),'''
new='''                ~value_converged,
                LightCurveInfo.UNCONVERGED,
                np.where(
                    integrated & ~seeds,
                    LightCurveInfo.SUPPORT_UNPROVEN,
                    np.where(
                        integrated & ~support,
                        LightCurveInfo.COVERAGE_UNCERTIFIED,
                        np.where(converged, LightCurveInfo.OK, LightCurveInfo.UNCONVERGED),
                    ),
                ),'''
assert old in s;s=s.replace(old,new,1)
old='''                value_converged=np.asarray(raw["value_converged"], dtype=bool).reshape(-1) &
                    np.isfinite(values),
                support_certified=support,
                diagnostics=raw,'''
new='''                value_converged=value_converged,
                support_certified=support,
                diagnostics=raw,
                seed_support_proven=seeds,
                frontier_discovery_completed=discovery,
                support_required=integrated,'''
assert old in s;s=s.replace(old,new,1)
# Preserve independent support metadata when the value record gains gradients.
s=s.replace('                    diagnostics=output_diagnostics(),\n','                    diagnostics=output_diagnostics(),\n                    seed_support_proven=result.seed_support_proven,\n                    frontier_discovery_completed=result.frontier_discovery_completed,\n                    support_required=result.support_required,\n',1)
s=s.replace('            diagnostics=output_diagnostics(),\n','            diagnostics=output_diagnostics(),\n            seed_support_proven=result.seed_support_proven,\n            frontier_discovery_completed=result.frontier_discovery_completed,\n            support_required=result.support_required,\n',1) if False else s
# Second constructor uses twelve-space indentation; do not match the first.
s=s.replace('            support_certified=result.support_certified,\n            diagnostics=output_diagnostics(),\n','            support_certified=result.support_certified,\n            diagnostics=output_diagnostics(),\n            seed_support_proven=result.seed_support_proven,\n            frontier_discovery_completed=result.frontier_discovery_completed,\n            support_required=result.support_required,\n',1)
p.write_text(s)
