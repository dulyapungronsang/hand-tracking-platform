export type GroupRole = 'DISPLAY' | 'DETECTOR';

export interface AuthAccount {
  accountId: string;
  username: string;
}

export interface AuthSession {
  token: string;
  account: AuthAccount;
}

export interface GroupMember {
  accountId: string;
  username: string;
  role: GroupRole;
  online: boolean;
}

export interface GroupState {
  groupCode: string;
  name: string;
  displayAccountId: string | null;
  members: GroupMember[];
}
