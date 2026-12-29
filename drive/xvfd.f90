! XVFDBL: positive-sequence, unity-PF averaged drive on a pure active-power load.
! CON offsets and units are defined in drive/xvfd.py. All memory is per load.
subroutine XVFDBL(ix,slotx,privatex)
!DEC$ ATTRIBUTES DLLEXPORT :: XVFDBL
  include 'comon4.ins'
  implicit none
  integer ix,slotx,privatex,ka,ja,la,bb
  real vx,vgx,ixg,ex,wx,tx,vfx,icmd,tcmd,tlx,derate
  if(mode>4) return
  ka=ldstr2(1,privatex)
  if(mode==4) then
    ninteg=max(ninteg,ka+4)
    return
  endif
  bb=numlod(ix)
  if(bb<=0) return
  ja=ldstrt(1,slotx)
  la=ldstr2(2,privatex)
  vx=abs(volt(bb))
  if(mode==1) then
    state(ka:ka+3)=1.
    state(ka+4)=vx
    var(la)=vx
    var(la+1)=1.
    var(la+2)=-1.
    dstate(ka:ka+4)=0.
    return
  endif
  vfx=state(ka+4)
  ex=state(ka+1)
  if(mode==3) then
    ! Store first crossing time, never sum DELT over repeated calls.
    if(vfx<con(ja+11)) then
      if(var(la+2)<0.) var(la+2)=time
      if(time-var(la+2)>=con(ja+12)-1.e-6) var(la+1)=0.
    else
      var(la+2)=-1.
    endif
    if(ex<=con(ja+13)) var(la+1)=0.
    return
  endif
  if(mode/=2) return
  vgx=vx/var(la)
  ixg=state(ka)
  wx=max(0.,state(ka+2))
  tx=state(ka+3)
  derate=min(1.,max(0.,(ex-con(ja+8))/(con(ja+9)-con(ja+8))))
  tcmd=var(la+1)*derate*min(con(ja+6),max(0.,1.+con(ja+5)*(1.-wx)))
  icmd=var(la+1)*min(con(ja+4),max(0.,(tx*wx+con(ja+3)*(1.-ex))/max(.10,vgx)))
  tlx=1.
  if(con(ja+7)>0.) tlx=wx**con(ja+7)
  tlx=tlx*min(1.,wx/.02)
  dstate(ka)=(icmd-ixg)/con(ja)
  dstate(ka+1)=(vgx*ixg-tx*wx)/con(ja+1)
  dstate(ka+2)=(tx-tlx)/(2.*con(ja+2))
  dstate(ka+3)=(tcmd-tx)/con(ja+10)
  dstate(ka+4)=(vx-vfx)/con(ja+14)
end subroutine

subroutine TVFDBL(ix,slotx,privatex)
!DEC$ ATTRIBUTES DLLEXPORT :: TVFDBL
  include 'comon4.ins'
  implicit none
  integer ix,slotx,privatex,ka,la,bb
  real,external::cnstpq
  real vx,px,oldx
  bb=numlod(ix)
  if(bb<=0)return
  ka=ldstr2(1,privatex)
  la=ldstr2(2,privatex)
  ! During STRT, leave the base load untouched until dynamic states are ready.
  if(time<0.)then
    tpload(ix)=real(clodfr(1,ix))
    tqload(ix)=0.
    return
  endif
  if(.not.(var(la)>.8.and.var(la)<1.2))return
  vx=abs(volt(bb))
  oldx=real(clodfr(1,ix))
  px=oldx*vx*state(ka)/var(la)
  if(vx<pqbrak) oldx=oldx*cnstpq(vx)
  tpload(ix)=px
  tqload(ix)=0.
  if(vx>1.e-7) curnt(bb)=curnt(bb)+volt(bb)*((oldx-px)/(vx*vx))
end subroutine
