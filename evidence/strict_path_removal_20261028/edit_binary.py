from pathlib import Path
import re
root=Path('src/lcbinint/magnification/algebraic_boundary')
def end(s,i):
 a=b=c=0;seen=False
 for j in range(i,len(s)):
  x=s[j]
  if x=='(':a+=1
  elif x==')':a-=1
  elif x=='[':b+=1
  elif x==']':b-=1
  elif x=='{':c+=1;seen=True
  elif x=='}':
   c-=1
   if seen and c==a==b==0:return j+1
  elif x==';' and a==b==c==0:return j+1
 raise RuntimeError(s[i:i+60])
for p in [root/'adaptive_radial.hpp',root/'tangent/adaptive_radial.hpp']:
 s=p.read_text().replace('None, Strict, ValueFirst','None, ValueFirst').replace('    case GradientPolicy::Strict: return "Strict";\n','').replace('GradientPolicy::Strict','GradientPolicy::ValueFirst')
 a=s.index('    std::array<double,5> grad_atol');b=s.index('\n};',a)
 s=s[:a]+'''    double budget(double Q) const {
        return std::max(mu_atol,mu_rtol*std::fabs(Q));
    }'''+s[b:]
 a=s.index('    size_t value_first_gradient_node_budget=');b=s.index('    bool collect_diagnostics=',a);s=s[:a]+s[b:]
 a=s.index('    // Experimental derivative-only controller.');b=s.index('    // HybridEmbedded',a);s=s[:a]+s[b:]
 s=s.replace('    std::array<double,5> gradient_error{};\n','').replace('    bool gradient_phase=false,value_resolved=false;','    bool value_resolved=false;')
 s=s.replace('size_t first_value_pass_nodes=0,first_gradient_error_pass_nodes=0,first_gradient_contract_nodes=0;','size_t first_value_pass_nodes=0;').replace('    unsigned gradient_error_pass_mask=0,gradient_contract_mask=0;\n','')
 s=s.replace('grad_mu{},estimated_abs_error_grad{}','grad_mu{}').replace('    std::array<bool,5> grad_converged{};\n','')
 a=s.index('    for(int j=0;j<6;++j) {',s.index('inline bool valid_config'));b=s.index('    if(!std::isfinite(c.nested_difference_safety)',a)
 s=s[:a]+'''    if(!std::isfinite(c.tol.mu_atol)||!std::isfinite(c.tol.mu_rtol)||
       c.tol.mu_atol<0||c.tol.mu_rtol<0||!(c.tol.mu_atol>0||c.tol.mu_rtol>0))return false;
'''+s[b:]
 s=s.replace('(c.angular_adaptive || c.gradient_adaptive)','c.angular_adaptive').replace('(cfg.angular_adaptive || cfg.gradient_adaptive)','cfg.angular_adaptive')
 s=s.replace(' || cfg.gradient_local_refinement','')
 # Derivatives accumulate at every node; their error ledgers do not exist.
 s=s.replace('if(cfg.fused_value_mesh && j>0) {\n                p.error[j]=kAdaptiveUnresolvedError;p.gradient_resolved[j-1]=false;continue;\n            }','if(j>0) {p.gradient_resolved[j-1]=!p.gradient_invalid[j-1];continue;}')
 a=s.index('        if(j>=error_components) {',s.index('    p.value_resolved=true;')) if '        if(j>=error_components) {' in s else s.index('        p.q[j]=q[j].get();p.inner[j]',s.index('    p.value_resolved=true;'));b=s.index('        p.q[j]=q[j].get();p.inner[j]',a)
 s=s[:a]+'''        if(j>0) {p.q[j]=q[j].get();p.gradient_resolved[j-1]=!p.gradient_invalid[j-1]&&std::isfinite(p.q[j]);continue;}
'''+s[b:]
 a=s.index('        // Separate derivative estimate:');b=s.index('        p.radial[j]=',a);s=s[:a]+s[b:]
 # Value-only adaptation; no post-value derivative phase.
 a=s.index('    bool gradient_phase=false,invalid=false;');b=s.index('    std::array<bool,5> last_gradient_pass',a);s=s[:a]+'    bool invalid=false;\n'+s[b:]
 for pattern in ['if(gradient_phase && policy==GradientPolicy::ValueFirst &&','if(gradient_phase && cfg.gradient_local_refinement &&']:
  while pattern in s:
   a=s.index(pattern);c=s.index('(',a);depth=1;i=c+1
   while depth:
    if s[i]=='(':depth+=1
    elif s[i]==')':depth-=1
    i+=1
   b=end(s,i);s=s[:a]+s[b:]
 s=s.replace('record.value_error=p.error[0];record.gradient_phase=gradient_phase;','record.value_error=p.error[0];')
 s=re.sub(r'\s*for\(int j=0;j<5;\+\+j\)record\.gradient_error\[j\]=[^;]+;','',s)
 s=s.replace('        if(gradient_phase)++gradient_rounds;\n','')
 # Gather scalar errors and finite derivatives separately.
 a=s.index('        std::array<bool,5> gradient_pass{},gradient_error_pass{};');b=s.index('        if(failure!=AdaptiveStop::Converged)',a)
 s=s[:a]+'''        std::array<bool,5> gradient_pass{};
        out.mu=total[0].get();out.estimated_abs_error_mu=errors[0].get();
        value_pass=value_pass && out.estimated_abs_error_mu<=cfg.tol.budget(out.mu);
        for(int j=0;j<nc;++j){
            if(j){out.grad_mu[j-1]=total[j].get();gradient_pass[j-1]=std::isfinite(out.grad_mu[j-1])&&!invalid_gradient_local[j-1];continue;}
            out.radial_error[0]=rad[0].get();out.inner_error[0]=inn[0].get();out.geometry_error[0]=geo[0].get();out.event_error[0]=evt[0].get();out.roundoff_error[0]=rnd[0].get();
        }
'''+s[b:]
 s=s.replace('            if(gradients){gradient_phase=true;gradient_start_nodes=stats.node_evaluations;gradient_rounds=0;}\n','')
 a=s.index('        bool all_gradient_error_pass=true;');b=s.index('        last_gradient_pass=gradient_pass;',a)
 s=s[:a]+'''        if(value_pass&&stats.first_value_pass_nodes==0)stats.first_value_pass_nodes=stats.node_evaluations;
'''+s[b:]
 a=s.index('        if(value_snapshot.valid && gradient_pass)break;');b=s.index('        size_t worst=0;',a);s=s[:a]+'        if(value_snapshot.valid)break;\n'+s[b:]
 a=s.index('            if(!value_snapshot.valid){',s.index('        size_t worst=0;'));b=s.index('            if(score>priority)',a)
 s=s[:a]+'''            score=p.error[0]/cfg.tol.budget(out.mu);
            if(!p.value_resolved)score=std::max(score,1.0);
'''+s[b:]
 s=s.replace('const int first_component=(!value_snapshot.valid)?0:1;','const int first_component=0;')
 s=s.replace('for(int j=first_component;j<nc;++j)','for(int j=first_component;j<1;++j)')
 s=re.sub(r'j\?out\.estimated_abs_error_grad\[j-1\]\s*:\s*out\.estimated_abs_error_mu','out.estimated_abs_error_mu',s)
 s=s.replace('const double dimension_margin=(gradient_phase && selective_gradient)\n                ? cfg.gradient_adaptive_dominance : 1.0;','const double dimension_margin=1.0;')
 s=s.replace('(policy==GradientPolicy::None || !gradient_phase) && ','')
 s=s.replace('        bool split_gradient=false;','        const bool split_gradient=false;')
 # Final derivative status records finite/geometry validity, never precision.
 a=s.index('            const bool finite=std::isfinite(out.grad_mu[j])');b=s.index('\n        }\n    }',a)
 s=s[:a]+'''            const bool finite=std::isfinite(out.grad_mu[j]);
            out.grad_quality[j]=invalid||gradient_invalid_seen[j]||!finite?GradientQuality::Invalid:GradientQuality::FiniteUncertified;
            out.grad_reason[j]=!finite||gradient_invalid_seen[j]?GradientReason::Nonfinite:gradient_reason(failure);'''+s[b:]
 s=re.sub(r'^\s*out\.grad_converged\[j\]=[^;]+;\n','\n',s,flags=re.M)
 s=s.replace('(policy!=GradientPolicy::ValueFirst||gradient_contract)','true')
 # Existing call shape no longer has a derivative component argument.
 s=re.sub(r'tol\.budget\(\s*[^,()]+,','tol.budget(',s)
 p.write_text(s)
