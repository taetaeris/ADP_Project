#pragma once  // 김도형
#include <vector>  // 김도형
#include <array>  // 김도형
#include <cmath>  // 김도형
#include <algorithm>  // 김도형

// Two control blocks of 4 x 50 ms. Replan at every controller tick.  // 김도형
inline double predictive_steer(const std::vector<std::array<double,8>>& path,  // 김도형
 const std::array<double,3>& pose, double v, double wheel, double last, double pp){  // 김도형
  if(path.size()<3 || !(v>=0.7 && v<20 && wheel>0.1 && wheel<1)) return pp;  // 김도형
  double closest=1.0;  // 김도형
  size_t i=0;  // 김도형
  for(size_t j=0;j<path.size();++j){  // 김도형
    double d=std::hypot(path[j][0]-pose[0],path[j][1]-pose[1]);  // 김도형
    if(d<closest){closest=d;i=j;}  // 김도형
  }  // 김도형
  if(closest>=1) return pp;  // 김도형
  const double ds=v*0.05;  // 김도형 — 50 ms 동안 이동할 거리
  double s=0;  // 김도형
  std::array<std::array<double,3>,8> ref;  // 김도형
  for(int k=0;k<8;++k){  // 김도형
    while(true){  // 김도형
      if(i+1>=path.size()) return pp;  // 김도형
      double dx=path[i+1][0]-path[i][0], dy=path[i+1][1]-path[i][1];  // 김도형
      double len=std::hypot(dx,dy);  // 김도형
      if(!std::isfinite(len)||len>1) return pp;  // 김도형
      if(len>1e-6 && s+len>=(k+1)*ds){  // 김도형
        double a=((k+1)*ds-s)/len;  // 김도형
        ref[k]={path[i][0]+a*dx,path[i][1]+a*dy,std::atan2(dy,dx)};  // 김도형
        break;  // 김도형
      }  // 김도형
      s+=len;  // 김도형
      ++i;  // 김도형
    }  // 김도형
  }  // 김도형
  double best=1e100, out=pp;  // 김도형
  for(int a=-4;a<=4;++a){  // 김도형 — 두 구간의 조향 후보 9 × 9개 비교
    double first=std::clamp(pp+a*.035,-.4,.4);  // 김도형
    for(int b=-4;b<=4;++b){  // 김도형
      double second=std::clamp(first+b*.055,-.4,.4);  // 김도형
      double x=pose[0], y=pose[1], h=pose[2], u=last;  // 김도형
      double cost=2*(first-pp)*(first-pp)+(second-first)*(second-first);  // 김도형
      for(int k=0;k<8;++k){  // 김도형
        double du=std::clamp((k<4?first:second)-u,-.08,.08);  // 김도형
        u+=du;  // 김도형
        double dh=ds*std::tan(u)/wheel;  // 김도형 — 자전거 모델로 방향각 변화 예측
        x+=ds*std::cos(h+.5*dh);  // 김도형
        y+=ds*std::sin(h+.5*dh);  // 김도형
        h+=dh;  // 김도형
        double dx=x-ref[k][0],dy=y-ref[k][1];  // 김도형
        cost+=dx*dx+dy*dy+.35*(1-std::cos(h-ref[k][2]))+du*du;  // 김도형
      }  // 김도형
      if(cost<best){best=cost;out=first;}  // 김도형
    }  // 김도형
  }  // 김도형
  return std::clamp(std::clamp(out,last-.08,last+.08),-.4,.4);  // 김도형
}  // 김도형

inline double straight_speed(const std::vector<std::array<double,8>>& path,  // 김도형
 const std::array<double,3>& pose,double d,double steer,double v,double cmd){  // 김도형
  if(!(cmd>1 && v>1 && cmd>=v-.05 && std::abs(d)<.10 && std::abs(steer)<.045)) return cmd;  // 김도형
  size_t i=0;  // 김도형
  double best=.22;  // 김도형
  for(size_t j=0;j<path.size();++j){  // 김도형
    double r=std::hypot(path[j][0]-pose[0],path[j][1]-pose[1]);  // 김도형
    if(r<best){best=r;i=j;}  // 김도형
  }  // 김도형
  if(best>=.22) return cmd;  // 김도형
  const double preview=std::max(1.5,.55*std::max(v,cmd));  // 김도형 — 최소 1.5 m 또는 0.55초분의 전방 경로 확인
  double distance=0;  // 김도형
  for(;i+1<path.size();++i){  // 김도형
    const auto &p=path[i], &q=path[i+1];  // 김도형
    double ds=std::hypot(q[0]-p[0],q[1]-p[1]);  // 김도형
    if(!(ds>0 && ds<.5 && std::abs(p[5])<.10 && std::abs(q[5])<.10 &&  // 김도형
         std::cos(p[6]-pose[2])>.992 && q[2]>=cmd-.10)) return cmd;  // 김도형
    distance+=ds;  // 김도형
    if(distance>=preview) return cmd+std::min(.08*cmd,.5);  // 김도형 — 기존 속도의 8%만큼 추가하되 최대 0.5 m/s로 제한
  }  // 김도형
  return cmd;  // 김도형
}  // 김도형
